from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Any, List, Tuple
import os, json, re
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from benchrna.core.schema import Sample
from benchrna.tasks.base import Task
from benchrna.core.seed import set_seed


INTER_BASE_BINARY_TASK_TYPES = {"inter_base_binary", "inter_base_binary_cls", "pairwise_binary", "pairwise_binary_cls"}
INTER_BASE_REG_TASK_TYPES = {"inter_base_reg", "pairwise_reg"}
INTER_BASE_TASK_TYPES = INTER_BASE_BINARY_TASK_TYPES | INTER_BASE_REG_TASK_TYPES


def _inter_base_keys(batch: dict) -> tuple[str, str]:
    if "inter_base_labels" in batch and "inter_base_mask" in batch:
        return "inter_base_labels", "inter_base_mask"
    return "pair_labels", "pair_mask"


def _build_scheduler(optimizer, scheduler_type: str, total_steps: int, warmup_steps: int = 0, min_lr_ratio: float = 0.0):
    st = str(scheduler_type or "none").lower().strip()
    if st in {"none", "off", ""}:
        return None

    total_steps = max(int(total_steps), 1)
    warmup_steps = max(int(warmup_steps), 0)
    min_lr_ratio = float(min_lr_ratio)

    def lr_lambda(step: int):
        s = int(step)
        if warmup_steps > 0 and s < warmup_steps:
            return max(s / max(warmup_steps, 1), 1e-8)

        progress = (s - warmup_steps) / max(total_steps - warmup_steps, 1)
        progress = min(max(progress, 0.0), 1.0)

        if st == "linear":
            mult = 1.0 - progress
        elif st == "cosine":
            mult = 0.5 * (1.0 + np.cos(np.pi * progress))
        else:
            raise ValueError(f"Unknown scheduler='{scheduler_type}', use none|linear|cosine")

        return max(min_lr_ratio, mult)

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def _supports_offset_mapping(tokenizer) -> bool:
    try:
        tok = tokenizer(["ACGU"], return_offsets_mapping=True)
        return "offset_mapping" in tok
    except Exception:
        return False


def _tokenize_with_optional_offsets(tokenizer, sequences, max_len: int):
    kwargs = dict(
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_len,
        return_attention_mask=True,
    )
    ask_offsets = _supports_offset_mapping(tokenizer)
    if ask_offsets:
        kwargs["return_offsets_mapping"] = True
    tok = tokenizer(sequences, **kwargs)

    # Some tokenizers accept return_offsets_mapping but do not actually return it.
    has_offsets = ("offset_mapping" in tok)
    return tok, has_offsets


def _normalize_token_text(tok: str) -> str:
    t = str(tok)
    for p in ("##", "Ġ", "▁"):
        if t.startswith(p):
            t = t[len(p):]
    return t.upper().replace("U", "T")


def _is_base_token_text(tok: str) -> bool:
    t = _normalize_token_text(tok)
    if len(t) == 0:
        return False
    return all(ch in "ACGTN" for ch in t)


def _infer_kmer_stride(base_tokens: List[str]) -> tuple[int, int] | None:
    toks = [_normalize_token_text(t) for t in base_tokens if _is_base_token_text(t)]
    if len(toks) == 0:
        return None

    lens = [len(t) for t in toks]
    if len(set(lens)) != 1:
        return None

    k = lens[0]
    if k <= 0:
        return None
    if k == 1:
        return (1, 1)

    pairs = list(zip(toks[:-1], toks[1:]))
    if len(pairs) == 0:
        return (k, k)

    ovl_hits = sum(1 for a, b in pairs if a[1:] == b[:-1])
    ovl_ratio = ovl_hits / max(len(pairs), 1)
    stride = 1 if ovl_ratio >= 0.6 else k
    return (k, stride)


def _infer_offset_mapping_from_fixed_tokens(tokenizer, input_ids: torch.Tensor, attention_mask: torch.Tensor, seq_len: int):
    if not hasattr(tokenizer, "convert_ids_to_tokens"):
        return None

    ids = input_ids.detach().cpu().tolist()
    mask = attention_mask.detach().cpu().tolist()
    tokens = tokenizer.convert_ids_to_tokens(ids)

    base_tokens = [tokens[i] for i, m in enumerate(mask) if m and _is_base_token_text(tokens[i])]
    ks = _infer_kmer_stride(base_tokens)
    if ks is None:
        return None
    k, stride = ks

    offsets = [[0, 0] for _ in range(len(tokens))]
    cursor = 0
    for i, m in enumerate(mask):
        if not m:
            continue
        tok = tokens[i]
        if not _is_base_token_text(tok):
            continue
        st = cursor
        ed = min(st + k, seq_len)
        if st < seq_len and ed > st:
            offsets[i] = [st, ed]
        cursor += stride

    return offsets


def _ensure_offset_mapping(tok1, tokenizer, samples: List[Sample], has_offsets: bool):
    if has_offsets:
        return True

    try:
        input_ids = tok1["input_ids"]
        attention_mask = tok1["attention_mask"]
    except Exception:
        return False

    inferred = []
    ok = True
    for b, s in enumerate(samples):
        off = _infer_offset_mapping_from_fixed_tokens(
            tokenizer=tokenizer,
            input_ids=input_ids[b],
            attention_mask=attention_mask[b],
            seq_len=len(s.sequence),
        )
        if off is None:
            ok = False
            break
        inferred.append(off)

    if not ok:
        return False

    tok1["offset_mapping"] = torch.tensor(inferred, dtype=torch.long)
    return True


def _should_apply_span_pos_for_sample(offsets: torch.Tensor, mode: str) -> bool:
    if mode == "on":
        return True
    if mode == "off":
        return False

    # auto: apply only when spans are effectively non-overlapping and at least one span length > 1
    valid = []
    for t in range(offsets.shape[0]):
        st = int(offsets[t, 0].item())
        ed = int(offsets[t, 1].item())
        if ed > st:
            valid.append((st, ed))

    if len(valid) == 0:
        return False

    has_long_span = any((ed - st) > 1 for st, ed in valid)
    if not has_long_span:
        return False

    prev_ed = -1
    for st, ed in valid:
        if st < prev_ed:
            return False
        prev_ed = max(prev_ed, ed)
    return True

def _map_token_tensor_to_base(
    token_tensor: torch.Tensor,
    offset_mapping: torch.Tensor,
    base_len: int,
    span_pos_mode: str = "off",
    span_pos_alpha: float = 0.15,
) -> torch.Tensor:
    """Map token-level tensor [B,L,*] to base-level [B,base_len,*] by mean over covering tokens.

    span_pos_mode:
      - off: plain averaging
      - on: always apply intra-span positional weighting
      - auto: apply positional weighting only for non-overlapping spans with length>1
    """
    if token_tensor.dim() == 2:
        token_tensor = token_tensor.unsqueeze(-1)
        squeeze_last = True
    else:
        squeeze_last = False

    B, L, D = token_tensor.shape
    dev = token_tensor.device
    offsets = offset_mapping.to(dev)

    base = torch.zeros((B, base_len, D), dtype=token_tensor.dtype, device=dev)
    cnt = torch.zeros((B, base_len, 1), dtype=token_tensor.dtype, device=dev)

    mode = str(span_pos_mode).lower().strip()
    if mode not in {"off", "on", "auto"}:
        mode = "off"

    for b in range(B):
        apply_span_pos = _should_apply_span_pos_for_sample(offsets[b], mode)
        for t in range(L):
            st = int(offsets[b, t, 0].item())
            ed = int(offsets[b, t, 1].item())
            if ed <= st or st >= base_len:
                continue
            ed = min(ed, base_len)
            span = max(ed - st, 1)
            tok_vec = token_tensor[b, t]

            for pos in range(st, ed):
                if apply_span_pos:
                    rel = ((pos - st) + 0.5) / span - 0.5  # [-0.5, 0.5]
                    w = 1.0 + float(span_pos_alpha) * rel
                else:
                    w = 1.0
                base[b, pos] += tok_vec * w
                cnt[b, pos] += w

    base = base / cnt.clamp(min=1.0)
    if squeeze_last:
        base = base.squeeze(-1)
    return base


def _map_inter_base_token_to_base(
    pair_tensor: torch.Tensor,
    offset_mapping: torch.Tensor,
    base_len: int,
    span_pos_mode: str = "off",
    span_pos_alpha: float = 0.15,
) -> torch.Tensor:
    """Map inter-base token tensor [B,T,T] -> base-level [B,base_len,base_len].

    We map along row-token axis then along col-token axis using the same offsets.
    """
    if pair_tensor.dim() != 3:
        raise ValueError(f"pair tensor must be [B,T,T], got {tuple(pair_tensor.shape)}")

    row_mapped = _map_token_tensor_to_base(
        pair_tensor,
        offset_mapping,
        base_len,
        span_pos_mode=span_pos_mode,
        span_pos_alpha=span_pos_alpha,
    )  # [B,base,T]
    col_input = row_mapped.transpose(1, 2)  # [B,T,base]
    col_mapped = _map_token_tensor_to_base(
        col_input,
        offset_mapping,
        base_len,
        span_pos_mode=span_pos_mode,
        span_pos_alpha=span_pos_alpha,
    )  # [B,base,base]
    return col_mapped


# backward-compatible alias
def _map_pair_token_to_base(pair_tensor: torch.Tensor, offset_mapping: torch.Tensor, base_len: int, span_pos_mode: str = "off", span_pos_alpha: float = 0.15) -> torch.Tensor:
    return _map_inter_base_token_to_base(pair_tensor, offset_mapping, base_len, span_pos_mode=span_pos_mode, span_pos_alpha=span_pos_alpha)


def _map_base_tensor_to_codon(base_tensor: torch.Tensor) -> torch.Tensor:
    """Map base-level tensor [B,L,*] to codon-level [B,L//3,*] by mean pooling every 3 bases."""
    if base_tensor.dim() == 2:
        base_tensor = base_tensor.unsqueeze(-1)
        squeeze_last = True
    else:
        squeeze_last = False

    B, L, D = base_tensor.shape
    C = L // 3
    if C <= 0:
        out = base_tensor[:, :0]
    else:
        out = base_tensor[:, :C*3].reshape(B, C, 3, D).mean(dim=2)

    if squeeze_last:
        out = out.squeeze(-1)
    return out


def _is_missing_label_value(v) -> bool:
    if v is None:
        return True
    if isinstance(v, str):
        s = v.strip().lower()
        return s in {"", "null", "none", "nan", "na", "n/a", "missing"}
    try:
        return bool(np.isnan(v))
    except Exception:
        return False


def _parse_numeric_row(row_text: str) -> list[float]:
    toks = [t for t in re.split(r"[\s,]+", row_text.strip()) if t]
    vals = []
    for t in toks:
        vals.append(float(t))
    return vals


def _coerce_pairs(pairs_like, sample_id: str = "") -> list[tuple[int, int]]:
    """Parse pair list from list/tuple/json/string forms.

    Supported string examples:
      "1 10; 2 9; 3 8"
      "1,10;2,9"
      "(1,10) (2,9)"
      "[[1,10],[2,9]]"
    """
    if pairs_like is None:
        return []

    if isinstance(pairs_like, str):
        text = pairs_like.strip()
        if text == "":
            return []
        # try json first
        try:
            obj = json.loads(text)
            pairs_like = obj
        except Exception:
            # fallback: extract all ints and group by 2
            nums = [int(x) for x in re.findall(r"-?\d+", text)]
            if len(nums) < 2:
                return []
            return [(nums[i], nums[i + 1]) for i in range(0, len(nums) - 1, 2)]

    if isinstance(pairs_like, (list, tuple)):
        out = []
        for it in pairs_like:
            if isinstance(it, (list, tuple)) and len(it) >= 2:
                out.append((int(it[0]), int(it[1])))
        return out

    return []
def _coerce_pair_matrix(mat_like, sample_id: str = "", field_name: str = "matrix") -> torch.Tensor:
    """Convert inter-base labels to a 2D float tensor [L, L].

    Accepts nested lists/arrays/tensors, flattened square vectors, and
    string forms such as "0 1 0; 1 0 1; 0 1 0".
    """
    if isinstance(mat_like, str):
        text = mat_like.strip()
        if text == "":
            sid = f" sample_id={sample_id}" if sample_id else ""
            raise ValueError(f"inter-base {field_name} is empty string.{sid}")
        try:
            obj = json.loads(text)
            mat_like = obj
        except Exception:
            # row-separated matrix string: rows split by ';', cols by spaces/commas
            if ";" in text:
                rows = [r for r in text.split(";") if r.strip()]
                row_vals = [_parse_numeric_row(r) for r in rows]
                same_len = len({len(r) for r in row_vals}) == 1 and len(row_vals[0]) > 0
                if same_len:
                    return torch.tensor(row_vals, dtype=torch.float32)
                # fallback flatten if ragged
                flat = [v for r in row_vals for v in r]
                mat_like = flat
            else:
                # single row / flattened string
                mat_like = _parse_numeric_row(text)

    mat = torch.as_tensor(mat_like, dtype=torch.float32)

    # squeeze trivial singleton axes, e.g. [1,L,L] or [L,L,1]
    while mat.ndim > 2 and 1 in mat.shape:
        mat = mat.squeeze()

    if mat.ndim == 2:
        return mat

    if mat.ndim == 1:
        n = int(mat.numel())
        side = int(round(n ** 0.5))
        if side * side == n:
            return mat.view(side, side)
        sid = f" sample_id={sample_id}" if sample_id else ""
        raise ValueError(
            f"inter-base {field_name} must be 2D or flattened square; got 1D length={n}.{sid}"
        )

    sid = f" sample_id={sample_id}" if sample_id else ""
    raise ValueError(f"inter-base {field_name} must be matrix-like; got ndim={mat.ndim}.{sid}")


def _apply_inter_base_mask_rules(mask: torch.Tensor, ignore_diagonal: bool = True, upper_triangle_only: bool = True) -> torch.Tensor:
    out = mask.bool()
    L = out.shape[-1]
    if ignore_diagonal:
        eye = torch.eye(L, device=out.device, dtype=torch.bool)
        if out.dim() == 3:
            out = out & (~eye.unsqueeze(0))
        else:
            out = out & (~eye)
    if upper_triangle_only:
        tri = torch.triu(torch.ones((L, L), device=out.device, dtype=torch.bool), diagonal=1 if ignore_diagonal else 0)
        if out.dim() == 3:
            out = out & tri.unsqueeze(0)
        else:
            out = out & tri
    return out


# backward-compatible alias


def _apply_pair_mask_rules(mask: torch.Tensor, ignore_diagonal: bool = True, upper_triangle_only: bool = True) -> torch.Tensor:
    out = mask.bool()
    L = out.shape[-1]
    if ignore_diagonal:
        eye = torch.eye(L, device=out.device, dtype=torch.bool)
        if out.dim() == 3:
            out = out & (~eye.unsqueeze(0))
        else:
            out = out & (~eye)
    if upper_triangle_only:
        tri = torch.triu(torch.ones((L, L), device=out.device, dtype=torch.bool), diagonal=1 if ignore_diagonal else 0)
        if out.dim() == 3:
            out = out & tri.unsqueeze(0)
        else:
            out = out & tri
    return out


def _estimate_binary_pos_weight(task_type: str, loader: DataLoader, max_weight: float = 20.0) -> float:
    task_type = str(task_type)
    pos = 0.0
    neg = 0.0
    for batch in loader:
        if task_type == "binary_cls":
            y = batch["labels"].float()
            m = torch.ones_like(y, dtype=torch.bool)
        elif task_type in ["token_binary_cls", "codon_binary_cls"]:
            y = batch["labels"].float()
            m = batch["label_mask"].bool()
        elif task_type in ["pairwise_binary", "pairwise_binary_cls"]:
            y = batch["pair_labels"].float()
            m = batch["pair_mask"].bool()
        else:
            return 1.0
        yv = y[m]
        if yv.numel() == 0:
            continue
        p = (yv > 0.5).sum().item()
        n = (yv <= 0.5).sum().item()
        pos += float(p)
        neg += float(n)
    if pos <= 0:
        return 1.0
    w = neg / max(pos, 1e-8)
    w = max(1.0, min(float(max_weight), float(w)))
    return float(w)


def _best_binary_threshold(y: np.ndarray, score: np.ndarray, metric_fn, metric_name: str, threshold_grid: np.ndarray | None = None) -> tuple[float, float]:
    if threshold_grid is None:
        threshold_grid = np.linspace(0.05, 0.95, 19)
    best_t = 0.5
    best_m = -1e18
    for t in threshold_grid:
        pred = (score >= float(t)).astype(int)
        cur = float(metric_fn(y, pred))
        if np.isnan(cur):
            continue
        if cur > best_m:
            best_m = cur
            best_t = float(t)
    if best_m <= -1e17:
        best_m = float(metric_fn(y, (score >= 0.5).astype(int)))
        best_t = 0.5
    return best_t, float(best_m)

class Collator:
    def __init__(self, tokenizer, task_type: str, device: torch.device, max_len: int, label_ignore_value: float = -100.0, pair_ignore_diagonal: bool = True, pair_upper_triangle_only: bool = True):
        self.tokenizer = tokenizer
        self.task_type = task_type
        self.device = device
        self.max_len = max_len
        self.label_ignore_value = label_ignore_value
        self.pair_ignore_diagonal = pair_ignore_diagonal
        self.pair_upper_triangle_only = pair_upper_triangle_only

    def __call__(self, samples):
        return collate_fn(samples, self.tokenizer, self.task_type, self.device, self.max_len, self.label_ignore_value, self.pair_ignore_diagonal, self.pair_upper_triangle_only)


def collate_fn(samples: List[Sample], tokenizer, task_type: str, device: torch.device, max_len: int, label_ignore_value: float = -100.0, pair_ignore_diagonal: bool = True, pair_upper_triangle_only: bool = True):

    # ========= seq1 =========
    seqs1 = [s.sequence for s in samples]
    tok1, has_offsets = _tokenize_with_optional_offsets(tokenizer, seqs1, max_len)
    if (task_type.startswith("token_") or task_type.startswith("codon_") or (task_type.startswith("pairwise_") or task_type.startswith("inter_base_"))) and not has_offsets:
        has_offsets = _ensure_offset_mapping(tok1, tokenizer, samples, has_offsets)
    input_ids = tok1["input_ids"].to(device)
    attention_mask = tok1["attention_mask"].to(device)

    # ========= L*L matrix =========
    if task_type in INTER_BASE_TASK_TYPES:
        B, Ltok = input_ids.shape[:2]
        if has_offsets:
            base_lens = [len(s.sequence) for s in samples]
            L = max(base_lens) if base_lens else 0
            pair_labels = torch.zeros((B, L, L), dtype=torch.float32, device=device)
            pair_mask = torch.zeros((B, L, L), dtype=torch.bool, device=device)
            first_special_ids, last_special_ids = set(), set()
        else:
            L = Ltok
            pair_labels = torch.zeros((B, L, L), dtype=torch.float32, device=device)

            # token-valid mask (exclude optional special tokens like CLS/SEP/BOS/EOS)
            token_valid = attention_mask.bool().clone()
            first_special_ids = {getattr(tokenizer, "cls_token_id", None), getattr(tokenizer, "bos_token_id", None)}
            first_special_ids.discard(None)
            last_special_ids = {getattr(tokenizer, "sep_token_id", None), getattr(tokenizer, "eos_token_id", None)}
            last_special_ids.discard(None)
            for b in range(B):
                n_valid = int(attention_mask[b].sum().item())
                if n_valid <= 0:
                    continue
                first_id = int(input_ids[b, 0].item())
                last_id = int(input_ids[b, n_valid - 1].item())
                if first_id in first_special_ids:
                    token_valid[b, 0] = False
                if last_id in last_special_ids:
                    token_valid[b, n_valid - 1] = False

            # mask: valid token pairs with configurable structural rules
            pair_mask = (token_valid[:, :, None] & token_valid[:, None, :])
            pair_mask = _apply_inter_base_mask_rules(pair_mask, ignore_diagonal=pair_ignore_diagonal, upper_triangle_only=pair_upper_triangle_only)

        for b, s in enumerate(samples):
            if has_offsets:
                start = 0
                avail = base_lens[b]
            else:
                # infer sequence token span (exclude boundary specials if present)
                n_valid = int(attention_mask[b].sum().item())
                start = 0
                end = n_valid
                if n_valid > 0:
                    if int(input_ids[b, 0].item()) in first_special_ids:
                        start = 1
                    if n_valid - 1 >= start and int(input_ids[b, n_valid - 1].item()) in last_special_ids:
                        end = n_valid - 1
                avail = max(end - start, 0)

            if task_type in INTER_BASE_BINARY_TASK_TYPES:
                if s.matrix is not None:
                    mat = _coerce_pair_matrix(s.matrix, sample_id=str(getattr(s, "id", "")), field_name="matrix")
                    h = min(avail, mat.shape[0]); w = min(avail, mat.shape[1])
                    pair_labels[b, start:start + h, start:start + w] = (mat[:h, :w] > 0.5).float().to(device)
                    sample_mask = torch.zeros((L, L), dtype=torch.bool, device=device)
                    sample_mask[start:start + h, start:start + w] = True
                    sample_mask = _apply_inter_base_mask_rules(sample_mask, ignore_diagonal=pair_ignore_diagonal, upper_triangle_only=pair_upper_triangle_only)
                    pair_mask[b] = sample_mask
                elif s.pairs is not None:
                    pairs = _coerce_pairs(s.pairs, sample_id=str(getattr(s, "id", "")))
                    is_zero_based = any((i == 0 or j == 0) for i, j in pairs)
                    # pairs only define positive edges; negatives should still be supervised
                    # on all valid upper-triangle positions within this sample span.
                    sample_mask = torch.zeros((L, L), dtype=torch.bool, device=device)
                    sample_mask[start:start + avail, start:start + avail] = True
                    sample_mask = _apply_inter_base_mask_rules(sample_mask, ignore_diagonal=pair_ignore_diagonal, upper_triangle_only=pair_upper_triangle_only)
                    for i, j in pairs:
                        if not is_zero_based:
                            i -= 1
                            j -= 1
                        if 0 <= i < L and 0 <= j < L:
                            pair_labels[b, i, j] = 1.0
                            pair_labels[b, j, i] = 1.0
                            if i < j:
                                sample_mask[i, j] = True
                            elif j < i:
                                sample_mask[j, i] = True
                    pair_mask[b] = sample_mask
                else:
                    # For SSP/CMP style datasets: label is usually an LxL matrix string,
                    # rows split by ';' and elements split by spaces.
                    mat = _coerce_pair_matrix(s.label, sample_id=str(getattr(s, "id", "")), field_name="label")
                    if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
                        sid = str(getattr(s, "id", ""))
                        raise ValueError(
                            f"inter_base_binary expects square matrix labels when pairs/matrix are absent; "
                            f"got shape={tuple(mat.shape)}" + (f" sample_id={sid}" if sid else "")
                        )
                    h = min(avail, mat.shape[0]); w = min(avail, mat.shape[1])
                    pair_labels[b, start:start + h, start:start + w] = (mat[:h, :w] > 0.5).float().to(device)
                    sample_mask = torch.zeros((L, L), dtype=torch.bool, device=device)
                    sample_mask[start:start + h, start:start + w] = True
                    sample_mask = _apply_inter_base_mask_rules(sample_mask, ignore_diagonal=pair_ignore_diagonal, upper_triangle_only=pair_upper_triangle_only)
                    pair_mask[b] = sample_mask
            else:
                # inter_base_reg expects real-valued matrix labels (LxL), not pair-index strings.
                use_matrix = s.matrix is not None
                raw = s.matrix if use_matrix else s.label
                field_name = "matrix" if use_matrix else "label"
                mat = _coerce_pair_matrix(raw, sample_id=str(getattr(s, "id", "")), field_name=field_name)
                if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
                    sid = str(getattr(s, "id", ""))
                    hint = "DMP/inter_base_reg expects float matrix labels with shape LxL (or flattened square)."
                    raise ValueError(
                        f"inter_base_reg got non-square {field_name} shape={tuple(mat.shape)}"
                        + (f" sample_id={sid}. " if sid else ". ")
                        + hint
                    )
                h = min(avail, mat.shape[0]); w = min(avail, mat.shape[1])
                pair_labels[b, start:start + h, start:start + w] = mat[:h, :w].to(device)
                sample_mask = torch.zeros((L, L), dtype=torch.bool, device=device)
                sample_mask[start:start + h, start:start + w] = True
                sample_mask = _apply_inter_base_mask_rules(sample_mask, ignore_diagonal=pair_ignore_diagonal, upper_triangle_only=pair_upper_triangle_only)
                pair_mask[b] = sample_mask

        out = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "inter_base_labels": pair_labels,
            "inter_base_mask": pair_mask,
            "pair_labels": pair_labels,
            "pair_mask": pair_mask,
        }
        if has_offsets:
            out["offset_mapping"] = tok1.get("offset_mapping").cpu()
        return out

    # ========= optional seq1 =========
    batch = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
    }

    # ========= optional seq2 =========
    has_pair = samples[0].sequence2 is not None
    if has_pair:
        seqs2 = [s.sequence2 for s in samples]
        if any(s2 is None for s2 in seqs2):
            raise ValueError("Mixed None sequence2 detected.")

        tok2 = tokenizer(
            seqs2,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_len,
            return_attention_mask=True,
        )

        batch["input_ids2"] = tok2["input_ids"].to(device)
        batch["attention_mask2"] = tok2["attention_mask"].to(device)

    # ========= labels =========
    labels_raw = [s.label for s in samples]

    # ====== TOKEN LEVEL ======
    if task_type.startswith("token_") or task_type.startswith("codon_"):

        # Prefer base-level supervision directly when offsets are available.
        if has_offsets:
            B = len(samples)
            base_lens = [len(lab) for lab in labels_raw]
            base_max = max(base_lens) if len(base_lens) else 0
            IGNORE = -100

            if task_type in ["token_multiclass_cls", "token_cls", "codon_multiclass_cls"]:
                labels = torch.full((B, base_max), IGNORE, dtype=torch.long, device=device)
            elif task_type in ["token_binary_cls", "codon_binary_cls"]:
                labels = torch.zeros((B, base_max), dtype=torch.float32, device=device)
            elif task_type in ["token_reg", "codon_reg"]:
                first = labels_raw[0]
                if isinstance(first[0], (float, int)):
                    K = 1
                else:
                    K = len(first[0])
                labels = torch.zeros((B, base_max, K), dtype=torch.float32, device=device)
            else:
                raise ValueError(f"Unknown token task_type={task_type}")

            label_mask = torch.zeros((B, base_max), dtype=torch.bool, device=device)

            for i, lab in enumerate(labels_raw):
                n = min(len(lab), base_max)
                for j in range(n):
                    v = lab[j]
                    missing = _is_missing_label_value(v)
                    if task_type in ["token_multiclass_cls", "token_cls", "codon_multiclass_cls"]:
                        if not missing:
                            vv = int(v)
                            if vv != int(label_ignore_value):
                                labels[i, j] = vv
                                label_mask[i, j] = True
                    elif task_type in ["token_binary_cls", "codon_binary_cls"]:
                        if not missing:
                            vv = float(v)
                            if vv != float(label_ignore_value):
                                labels[i, j] = vv
                                label_mask[i, j] = True
                    else:
                        if K == 1:
                            if not missing:
                                vv = float(v)
                                if vv != float(label_ignore_value):
                                    labels[i, j, 0] = vv
                                    label_mask[i, j] = True
                        else:
                            if isinstance(v, (list, tuple)) and len(v) == K:
                                row_missing = False
                                row_vals = []
                                for vk in v:
                                    if _is_missing_label_value(vk):
                                        row_missing = True
                                        break
                                    row_vals.append(float(vk))
                                if (not row_missing) and (not any(rv == float(label_ignore_value) for rv in row_vals)):
                                    labels[i, j] = torch.tensor(row_vals, dtype=torch.float32, device=device)
                                    label_mask[i, j] = True

            batch["labels"] = labels
            batch["label_mask"] = label_mask
            batch["offset_mapping"] = tok1.get("offset_mapping").cpu()
            return batch

        # Legacy fallback without offsets: treat labels as token-level labels
        B, L = input_ids.shape[:2]
        IGNORE = -100

        if task_type in ["token_multiclass_cls", "token_cls", "codon_multiclass_cls"]:
            labels = torch.full((B, L), IGNORE, dtype=torch.long, device=device)
        elif task_type in ["token_binary_cls", "codon_binary_cls"]:
            labels = torch.zeros((B, L), dtype=torch.float32, device=device)
        elif task_type in ["token_reg", "codon_reg"]:
            first = labels_raw[0]
            if isinstance(first[0], (float, int)):
                K = 1
            else:
                K = len(first[0])
            labels = torch.zeros((B, L, K), dtype=torch.float32, device=device)
        else:
            raise ValueError(f"Unknown token task_type={task_type}")

        label_mask = torch.zeros((B, L), dtype=torch.bool, device=device)

        for i, lab in enumerate(labels_raw):
            m = min(len(lab), L)
            for j in range(m):
                v = lab[j]
                missing = _is_missing_label_value(v)
                if task_type in ["token_multiclass_cls", "token_cls", "codon_multiclass_cls"]:
                    if not missing:
                        vv = int(v)
                        if vv != int(label_ignore_value):
                            labels[i, j] = vv
                            label_mask[i, j] = True
                elif task_type in ["token_binary_cls", "codon_binary_cls"]:
                    if not missing:
                        vv = float(v)
                        if vv != float(label_ignore_value):
                            labels[i, j] = vv
                            label_mask[i, j] = True
                else:
                    if K == 1:
                        if not missing:
                            vv = float(v)
                            if vv != float(label_ignore_value):
                                labels[i, j, 0] = vv
                                label_mask[i, j] = True
                    else:
                        if isinstance(v, (list, tuple)) and len(v) == K:
                            row_missing = False
                            row_vals = []
                            for vk in v:
                                if _is_missing_label_value(vk):
                                    row_missing = True
                                    break
                                row_vals.append(float(vk))
                            if (not row_missing) and (not any(rv == float(label_ignore_value) for rv in row_vals)):
                                labels[i, j] = torch.tensor(row_vals, dtype=torch.float32, device=device)
                                label_mask[i, j] = True

        label_mask = label_mask & attention_mask.bool()
        batch["labels"] = labels
        batch["label_mask"] = label_mask
        return batch

    # ====== SENTENCE LEVEL ======

    if task_type == "regression":
        labels = torch.tensor(labels_raw, dtype=torch.float32, device=device).view(-1, 1)

    elif task_type == "binary_cls":
        labels = torch.tensor(labels_raw, dtype=torch.float32, device=device).view(-1)

    elif task_type == "multitarget_regression":
        labels = torch.tensor(labels_raw, dtype=torch.float32, device=device)  # [B,K]

    elif task_type == "multi_label":
        labels = torch.tensor(labels_raw, dtype=torch.float32, device=device)  # [B,K]

    elif task_type == "multiclass_cls":
        labels = torch.tensor(labels_raw, dtype=torch.long, device=device).view(-1)

    else:
        raise ValueError(f"Unsupported task_type={task_type}")

    batch["labels"] = labels
    return batch


def _forward_inter_base_logits(
    model: torch.nn.Module,
    batch: dict,
    span_pos_mode: str = "off",
    span_pos_alpha: float = 0.15,
) -> torch.Tensor:
    """Forward inter-base logits strictly from encoder token embeddings.

    Path:
      encoder.encode -> token_embeddings [B,T,H]
      -> (optional) token->base mapping [B,L,H]
      -> pair_head -> inter-base logits [B,*,*]
    """
    out = model.encoder.encode(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
    )
    token_emb = out.token_embeddings
    if hasattr(model, "token_head"):
        token_emb = model.token_head(token_emb)

    if "offset_mapping" in batch:
        label_key, _ = _inter_base_keys(batch)
        base_len = batch[label_key].shape[1]
        token_emb = _map_token_tensor_to_base(
            token_emb,
            batch["offset_mapping"],
            base_len,
            span_pos_mode=span_pos_mode,
            span_pos_alpha=span_pos_alpha,
        )

    return model.pair_head(token_emb)


# backward-compatible alias
def _forward_pairwise_logits(model: torch.nn.Module, batch: dict, span_pos_mode: str = "off", span_pos_alpha: float = 0.15) -> torch.Tensor:
    return _forward_inter_base_logits(model, batch, span_pos_mode=span_pos_mode, span_pos_alpha=span_pos_alpha)


@dataclass
class TrainResult:
    metrics: Dict[str, float]

def train_eval(
    model: torch.nn.Module,
    task: Task,
    recipe,
    train_ds,
    valid_ds,
    test_ds,
    outdir: str,
    seed: int = 42,
    device: str = "cuda",
    max_len: int = 1024,
    span_pos_mode: str = "off",
    span_pos_alpha: float = 0.15,
    label_ignore_value: float = -100.0,
    binary_threshold: float = 0.5,
    binary_threshold_search: bool = True,
    binary_pos_weight_max: float = 20.0,
    pair_ignore_diagonal: bool = True,
    pair_upper_triangle_only: bool = True,
):
    os.makedirs(outdir, exist_ok=True)
    set_seed(seed)
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    model.to(dev)

    recipe.configure(model)
    opt = recipe.make_optimizer(model)

    train_collator = Collator(model.encoder.tokenizer, task.spec.task_type, dev, max_len, label_ignore_value=label_ignore_value, pair_ignore_diagonal=pair_ignore_diagonal, pair_upper_triangle_only=pair_upper_triangle_only)
    train_loader = DataLoader(
        train_ds,
        batch_size=recipe.cfg.batch_size,
        shuffle=True,
        num_workers=recipe.cfg.num_workers,
        collate_fn=train_collator,
    )
    total_steps = recipe.cfg.epochs * max(len(train_loader), 1)
    scheduler = _build_scheduler(
        opt,
        scheduler_type=getattr(recipe.cfg, "scheduler", "none"),
        total_steps=total_steps,
        warmup_steps=getattr(recipe.cfg, "warmup_steps", 0),
        min_lr_ratio=getattr(recipe.cfg, "min_lr_ratio", 0.0),
    )

    valid_loader = None
    if valid_ds is not None:
        valid_collator = Collator(model.encoder.tokenizer, task.spec.task_type, dev, max_len, label_ignore_value=label_ignore_value, pair_ignore_diagonal=pair_ignore_diagonal, pair_upper_triangle_only=pair_upper_triangle_only)
        valid_loader = DataLoader(
            valid_ds,
            batch_size=recipe.cfg.batch_size,
            shuffle=False,
            num_workers=recipe.cfg.num_workers,
            collate_fn=valid_collator,
        )
    test_collator = Collator(model.encoder.tokenizer, task.spec.task_type, dev, max_len, label_ignore_value=label_ignore_value, pair_ignore_diagonal=pair_ignore_diagonal, pair_upper_triangle_only=pair_upper_triangle_only)
    test_loader = DataLoader(
        test_ds,
        batch_size=recipe.cfg.batch_size,
        shuffle=False,
        num_workers=recipe.cfg.num_workers,
        collate_fn=test_collator,
    )

    best_metric = -1e18
    best_state = None
    best_threshold = float(binary_threshold)

    # optional automatic class weighting for binary tasks
    if task.spec.task_type in ["binary_cls", "token_binary_cls", "codon_binary_cls", "inter_base_binary", "inter_base_binary_cls", "pairwise_binary", "pairwise_binary_cls"]:
        pw = _estimate_binary_pos_weight(task.spec.task_type, train_loader, max_weight=binary_pos_weight_max)
        setattr(task, "pos_weight", float(pw))


    for epoch in range(1, recipe.cfg.epochs + 1):
        model.train()
        if not any(p.requires_grad for p in model.encoder.parameters()):
            model.encoder.eval()
        pbar = tqdm(train_loader, desc=f"epoch {epoch}/{recipe.cfg.epochs}")
        running_loss = 0.0
        n_steps = 0
        for batch in pbar:
            opt.zero_grad(set_to_none=True)
            if "input_ids2" in batch:
                logits = model(
                    batch["input_ids"], batch["attention_mask"],
                    batch["input_ids2"], batch["attention_mask2"],
                )
            else:
                logits = model(batch["input_ids"], batch["attention_mask"])

            if task.spec.task_type.startswith("token_") or task.spec.task_type.startswith("codon_"):
                if "offset_mapping" in batch:
                    if task.spec.task_type.startswith("codon_"):
                        base_len = batch["labels"].shape[1] * 3
                        logits = _map_token_tensor_to_base(logits, batch["offset_mapping"], base_len, span_pos_mode=span_pos_mode, span_pos_alpha=span_pos_alpha)
                        logits = _map_base_tensor_to_codon(logits)
                    else:
                        base_len = batch["labels"].shape[1]
                        logits = _map_token_tensor_to_base(logits, batch["offset_mapping"], base_len, span_pos_mode=span_pos_mode, span_pos_alpha=span_pos_alpha)
                loss = task.loss(logits, batch["labels"], batch["label_mask"])
            elif task.spec.task_type in INTER_BASE_TASK_TYPES:
                logits = _forward_inter_base_logits(
                    model,
                    batch,
                    span_pos_mode=span_pos_mode,
                    span_pos_alpha=span_pos_alpha,
                )
                inter_lab_key, inter_mask_key = _inter_base_keys(batch)
                loss = task.loss(logits, batch[inter_lab_key], batch[inter_mask_key])

            else:
                loss = task.loss(logits, batch["labels"])

            loss.backward()
            if recipe.cfg.grad_clip is not None:
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), recipe.cfg.grad_clip)
            opt.step()
            if scheduler is not None:
                scheduler.step()

            cur_loss = float(loss.detach().cpu())
            running_loss += cur_loss
            n_steps += 1
            if recipe.cfg.grad_clip is not None:
                gn = float(grad_norm.detach().cpu()) if torch.is_tensor(grad_norm) else float(grad_norm)
            else:
                gn = float("nan")
            pbar.set_postfix(loss=cur_loss, avg_loss=running_loss / max(n_steps, 1), lr=opt.param_groups[0]["lr"], grad_norm=gn)

        if valid_loader is not None:
            m = evaluate(model, task, valid_loader, span_pos_mode=span_pos_mode, span_pos_alpha=span_pos_alpha, binary_threshold=best_threshold, search_best_threshold=binary_threshold_search, pair_ignore_diagonal=pair_ignore_diagonal, pair_upper_triangle_only=pair_upper_triangle_only)
            # pick best by task metric
            cur = m["metric"]
            if np.isfinite(cur) and cur > best_metric:
                best_metric = cur
                best_threshold = float(m.get("best_threshold", best_threshold))
                best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
                with open(os.path.join(outdir, "valid_metrics.json"), "w", encoding="utf-8") as f:
                    json.dump(dict(m, epoch=epoch), f, indent=2)

    if valid_loader is not None and best_state is None:
        raise ValueError("No finite validation score. Check the labels, predictions and metric.")
    if best_state is not None:
        model.load_state_dict(best_state)

    test_metrics = evaluate(model, task, test_loader, span_pos_mode=span_pos_mode, span_pos_alpha=span_pos_alpha, binary_threshold=best_threshold, search_best_threshold=False, pair_ignore_diagonal=pair_ignore_diagonal, pair_upper_triangle_only=pair_upper_triangle_only, predictions_path=os.path.join(outdir, "test_predictions.npz"))
    if not np.isfinite(test_metrics["metric"]):
        raise ValueError("Non-finite test metric")
    if task.spec.task_type in ["binary_cls", "token_binary_cls", "codon_binary_cls", "inter_base_binary", "inter_base_binary_cls", "pairwise_binary", "pairwise_binary_cls"]:
        test_metrics["best_threshold"] = float(best_threshold)
    with open(os.path.join(outdir, "test_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(test_metrics, f, indent=2)
    return TrainResult(metrics=test_metrics)


def _parse_topk_metric(metric_name: str, default_k: int = 2) -> int | None:
    n = str(metric_name).lower().strip()
    if n == "topk_acc":
        return int(default_k)
    if n.startswith("top") and n.endswith("_acc"):
        body = n[3:-4]
        if body.isdigit():
            return max(int(body), 1)
    return None


def _topk_acc_from_scores(y_true: np.ndarray, scores: np.ndarray, k: int) -> float:
    y_true = np.asarray(y_true)
    scores = np.asarray(scores)
    if scores.ndim != 2 or len(y_true) == 0:
        return float("nan")
    kk = min(max(int(k), 1), scores.shape[1])
    topk = np.argpartition(scores, -kk, axis=1)[:, -kk:]
    hit = np.any(topk == y_true.reshape(-1, 1), axis=1)
    return float(np.mean(hit))


def _inter_base_special_metric(metric_name: str, sample_results: list[dict]) -> float:
    n = str(metric_name).lower().strip()
    vals = []
    for s in sample_results:
        y = s["y_true_flat"]
        score = s["y_score_flat"]
        i_idx = s["i_idx"]
        j_idx = s["j_idx"]
        L = max(int(s["seq_len"]), 1)

        if len(y) == 0:
            continue

        rel = (np.asarray(y) > 0.5).astype(float)
        score = np.asarray(score, dtype=float)
        dist = np.abs(np.asarray(i_idx) - np.asarray(j_idx))

        if n in {"p_at_l", "pl", "top_l_precision"}:
            keep = np.ones_like(rel, dtype=bool)
            k = max(L, 1)
        elif n == "short_l5":
            keep = (dist >= 5) & (dist < 24)
            k = max(L // 5, 1)
        elif n == "long_l5":
            keep = dist >= 24
            k = max(L // 5, 1)
        else:
            raise KeyError(n)

        idx = np.where(keep)[0]
        if len(idx) == 0:
            continue
        kk = min(k, len(idx))
        picked_local = idx[np.argsort(score[idx])[::-1][:kk]]
        vals.append(float(np.mean(rel[picked_local])))

    if len(vals) == 0:
        return float("nan")
    return float(np.mean(vals))


# backward-compatible alias
def _pairwise_special_metric(metric_name: str, sample_results: list[dict]) -> float:
    return _inter_base_special_metric(metric_name, sample_results)


@torch.no_grad()
def evaluate(model, task: Task, loader: DataLoader, span_pos_mode: str = "off", span_pos_alpha: float = 0.15, binary_threshold: float = 0.5, search_best_threshold: bool = False, pair_ignore_diagonal: bool = True, pair_upper_triangle_only: bool = True, predictions_path: str | None = None) -> Dict[str, float]:
    import numpy as np
    import torch

    model.eval()

    task_type = task.spec.task_type
    metric_name = task.spec.metric

    # ---------- inter-base binary ----------
    if task_type in INTER_BASE_TASK_TYPES:
        ys = []
        preds = []
        sample_results = []
        for batch in loader:
            logits = _forward_inter_base_logits(
                model,
                batch,
                span_pos_mode=span_pos_mode,
                span_pos_alpha=span_pos_alpha,
            )
            score = task.postprocess(logits)  # [B,L,L]

            B = score.shape[0]
            for b in range(B):
                inter_lab_key, inter_mask_key = _inter_base_keys(batch)
                mask_b = batch[inter_mask_key][b].bool()
                mask_b = _apply_inter_base_mask_rules(mask_b, ignore_diagonal=pair_ignore_diagonal, upper_triangle_only=pair_upper_triangle_only)

                true_b = batch[inter_lab_key][b]
                score_b = score[b]

                y_flat = true_b[mask_b].detach().cpu().numpy()
                s_flat = score_b[mask_b].detach().cpu().numpy()

                i_idx, j_idx = torch.where(mask_b)
                i_idx = i_idx.detach().cpu().numpy()
                j_idx = j_idx.detach().cpu().numpy()
                seq_len = int(batch["attention_mask"][b].sum().item()) if "attention_mask" in batch else int(mask_b.shape[0])

                sample_results.append({
                    "y_true_mat": true_b.detach().cpu().numpy(),
                    "y_score_mat": score_b.detach().cpu().numpy(),
                    "inter_base_mask": mask_b.detach().cpu().numpy(),
                    "pair_mask": mask_b.detach().cpu().numpy(),
                    "y_true_flat": y_flat,
                    "y_score_flat": s_flat,
                    "i_idx": i_idx,
                    "j_idx": j_idx,
                    "seq_len": seq_len,
                })

                if task_type in INTER_BASE_BINARY_TASK_TYPES and metric_name in ["acc", "f1", "pair_f1"]:
                    ys.append((y_flat > 0.5).astype(int))
                    preds.append(s_flat)
                else:
                    ys.append(y_flat)
                    preds.append(s_flat)

        if metric_name in ["p_at_l", "pl", "top_l_precision", "short_l5", "long_l5"]:
            val = _inter_base_special_metric(metric_name, sample_results)
            return {"metric_name": metric_name, "metric": float(val)}

        y = np.concatenate(ys) if len(ys) else np.array([])
        p = np.concatenate(preds) if len(preds) else np.array([])
        out = {"metric_name": task.spec.metric}
        if task_type in INTER_BASE_BINARY_TASK_TYPES and metric_name in ["acc", "f1", "pair_f1"]:
            if search_best_threshold:
                th, val = _best_binary_threshold(y, p, task.metric, metric_name)
                out["best_threshold"] = float(th)
            else:
                th = float(binary_threshold)
                val = float(task.metric(y, (p >= th).astype(int)))
                out["best_threshold"] = float(th)
        else:
            val = task.metric(y, p)
        out["metric"] = float(val)
        return out

    # ---------- other tasks ----------
    ys = []
    preds = []

    for batch in loader:
        # forward
        if "input_ids2" in batch:
            logits = model(
                batch["input_ids"], batch["attention_mask"],
                batch["input_ids2"], batch["attention_mask2"],
            )
        else:
            logits = model(batch["input_ids"], batch["attention_mask"])

        pred = task.postprocess(logits)

        # token-level: evaluate in base space when offsets are available
        if task_type.startswith("token_") or task_type.startswith("codon_"):
            if "offset_mapping" in batch:
                if task_type.startswith("codon_"):
                    base_len = batch["labels"].shape[1] * 3
                    pred = _map_token_tensor_to_base(pred, batch["offset_mapping"], base_len, span_pos_mode=span_pos_mode, span_pos_alpha=span_pos_alpha)
                    pred = _map_base_tensor_to_codon(pred)
                else:
                    base_len = batch["labels"].shape[1]
                    pred = _map_token_tensor_to_base(pred, batch["offset_mapping"], base_len, span_pos_mode=span_pos_mode, span_pos_alpha=span_pos_alpha)
            mask = batch["label_mask"].bool()
            ys.append(batch["labels"][mask].detach().cpu())
            preds.append(pred[mask].detach().cpu())
        else:
            ys.append(batch["labels"].detach().cpu())
            preds.append(pred.detach().cpu())

    if len(ys) == 0:
        return {"metric_name": metric_name, "metric": float("nan")}

    y = torch.cat(ys).numpy()
    p = torch.cat(preds).numpy()
    if predictions_path is not None:
        np.savez_compressed(predictions_path, y_true=y, y_score=p)

    # ---------- metric handling ----------
    # token classification needs special handling just like sentence-level classification
    if task_type in ["token_multiclass_cls", "token_cls", "codon_multiclass_cls"]:
        k = _parse_topk_metric(metric_name, default_k=2)
        if k is not None:
            val = _topk_acc_from_scores(y, p, k)
        elif metric_name in ["acc", "f1"]:
            y_pred = p.argmax(axis=-1)
            val = task.metric(y, y_pred)
        else:
            val = task.metric(y, p)
        return {"metric_name": metric_name, "metric": float(val)}

    if task_type in ["token_binary_cls", "codon_binary_cls"]:
        out = {"metric_name": metric_name}
        if metric_name in ["acc", "f1"]:
            if search_best_threshold:
                th, val = _best_binary_threshold(y, p, task.metric, metric_name)
            else:
                th = float(binary_threshold)
                val = float(task.metric(y, (p >= th).astype(int)))
            out["best_threshold"] = float(th)
        else:
            val = task.metric(y, p)
        out["metric"] = float(val)
        return out

    if task_type in ["token_reg", "codon_reg"]:
        val = task.metric(y, p)
        return {"metric_name": metric_name, "metric": float(val)}

    # Sequence-level metrics
    if task_type == "multiclass_cls":
        k = _parse_topk_metric(metric_name, default_k=2)
        if k is not None:
            val = _topk_acc_from_scores(y, p, k)
        elif metric_name in ["acc", "f1"]:
            y_pred = p.argmax(axis=-1)
            val = task.metric(y, y_pred)
        else:
            # fallback: use max probability as score
            val = task.metric(y, p.max(axis=-1))
    elif task_type == "binary_cls":
        if metric_name in ["acc", "f1"]:
            if search_best_threshold:
                th, val = _best_binary_threshold(y, p, task.metric, metric_name)
            else:
                th = float(binary_threshold)
                val = float(task.metric(y, (p >= th).astype(int)))
            return {"metric_name": metric_name, "metric": float(val), "best_threshold": float(th)}
        else:
            val = task.metric(y, p)
    else:
        val = task.metric(y, p)

    return {"metric_name": metric_name, "metric": float(val)}
