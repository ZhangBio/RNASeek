## benchrna/models/mrnagpt_encoder.py
from __future__ import annotations

from typing import Optional, Literal, List, Dict, Any

import torch

from benchrna.models.base import BaseEncoder, ModelOutput
from benchrna.core.registry import register_model


from benchrna.models.mrna_gpt.model import GPT, GPTConfig


POOL = Literal["mean", "cls"]

class _CodonVocabTokenizer:
    """Minimal word-level tokenizer from a plain vocab.txt (one token per line)."""

    def __init__(self, vocab_file: str):
        with open(vocab_file, "r", encoding="utf-8") as f:
            toks = [line.strip() for line in f if line.strip()]

        self.token_to_id = {t: i for i, t in enumerate(toks)}
        self.id_to_token = {i: t for t, i in self.token_to_id.items()}

        self.pad_token = "[PAD]" if "[PAD]" in self.token_to_id else None
        self.unk_token = "[UNK]" if "[UNK]" in self.token_to_id else None
        self.cls_token = "[CLS]" if "[CLS]" in self.token_to_id else None
        self.sep_token = "[SEP]" if "[SEP]" in self.token_to_id else None

        if self.pad_token is None:
            # safe fallback
            self.pad_token = self.unk_token

    @property
    def pad_token_id(self):
        return self.token_to_id.get(self.pad_token, 0)

    @property
    def unk_token_id(self):
        return self.token_to_id.get(self.unk_token, 0)

    @property
    def cls_token_id(self):
        tok = self.cls_token if self.cls_token is not None else self.unk_token
        return self.token_to_id.get(tok, 0)

    @property
    def sep_token_id(self):
        tok = self.sep_token if self.sep_token is not None else self.unk_token
        return self.token_to_id.get(tok, 0)

    def get_vocab(self):
        return dict(self.token_to_id)

    def convert_ids_to_tokens(self, ids):
        return [self.id_to_token.get(int(i), self.unk_token or "[UNK]") for i in ids]

    def __call__(self, token_lists, is_split_into_words=True, **kwargs):
        if not is_split_into_words:
            raise ValueError("_CodonVocabTokenizer expects pre-split token lists")

        add_special_tokens = kwargs.get("add_special_tokens", True)
        padding = kwargs.get("padding", True)
        truncation = kwargs.get("truncation", True)
        max_length = int(kwargs.get("max_length", 1024))
        return_tensors = kwargs.get("return_tensors", "pt")
        return_attention_mask = kwargs.get("return_attention_mask", True)

        all_ids = []
        for toks in token_lists:
            ids = [self.token_to_id.get(t, self.unk_token_id) for t in toks]
            if add_special_tokens:
                ids = [self.cls_token_id] + ids + [self.sep_token_id]
            if truncation and len(ids) > max_length:
                ids = ids[:max_length]
            all_ids.append(ids)

        if padding:
            tgt = max(len(x) for x in all_ids) if all_ids else 0
            tgt = min(tgt, max_length)
        else:
            tgt = None

        padded = []
        masks = []
        for ids in all_ids:
            if tgt is None:
                arr = ids
            else:
                arr = ids[:tgt] + [self.pad_token_id] * max(0, tgt - len(ids))
            padded.append(arr)
            if return_attention_mask:
                masks.append([1 if t != self.pad_token_id else 0 for t in arr])

        if return_tensors == "pt":
            out = {"input_ids": torch.tensor(padded, dtype=torch.long)}
            if return_attention_mask:
                out["attention_mask"] = torch.tensor(masks, dtype=torch.long)
            return out

        out = {"input_ids": padded}
        if return_attention_mask:
            out["attention_mask"] = masks
        return out


class _MRNAGPTTokenizerWrapper:


    def __init__(self, inner: Any, block_size: int, rna_to_dna: bool = False):
        self.inner = inner
        self.block_size = int(block_size)
        self.rna_to_dna = bool(rna_to_dna)

    # Delegate all unknown attrs to inner tokenizer (pad_token, get_vocab, etc.)
    def __getattr__(self, name: str):
        return getattr(self.inner, name)

    @property
    def pad_token(self):
        return self.inner.pad_token

    @pad_token.setter
    def pad_token(self, v):
        self.inner.pad_token = v

    @property
    def pad_token_id(self):
        return self.inner.pad_token_id

    def _normalize(self, s: str) -> str:
        s = (s or "").strip().upper()

        if self.rna_to_dna:
            s = s.replace("U", "T")
        else:
            s = s.replace("T", "U")
        return s

    def _to_codon_str(self, s: str) -> str:
        s = self._normalize(s)
        # Do NOT delete non-AUGC chars aggressively; it can shrink sequences to empty.
        # We keep them; any unknown codon will become [UNK] which is safer than deleting.
        if len(s) < 3:
            return ""
        n = (len(s) // 3) * 3
        s = s[:n]
        toks = [s[i : i + 3] for i in range(0, n, 3)]
        return " ".join(toks)

    def __call__(self, sequences: List[str], **kwargs) -> Dict[str, torch.Tensor]:
        codon_lists = [self._to_codon_str(s).split() for s in sequences]

        # mirror HF defaults used elsewhere in BenchRNA
        kwargs.setdefault("return_tensors", "pt")
        kwargs.setdefault("padding", True)
        kwargs.setdefault("truncation", True)
        kwargs.setdefault("max_length", self.block_size)
        kwargs.setdefault("return_attention_mask", True)
        kwargs.setdefault("add_special_tokens", True)

        return self.inner(
            codon_lists,
            is_split_into_words=True,
            **kwargs
        )


@register_model("mrnagpt_encoder")
class MRNAGPTEncoder(BaseEncoder):
    """
    BenchRNA adapter for mRNA-GPT.

    Key idea
    - self.tokenizer is a wrapper that performs codon tokenization inside __call__
      so the existing Collator that only knows "tokenizer(seqs,...)" will still work.

    Outputs:
      - token_embeddings: [B, L, H]
      - embeddings: [B, H] pooled from token_embeddings
    """

    def __init__(
        self,
        ckpt_path: str,
        vocab_file: str,
        block_size: int = 1024,
        pooling: POOL = "mean",
        rna_to_dna: bool = False,
        device_map: Optional[str] = None,  # kept for interface symmetry; unused
    ):
        super().__init__()
        self.pooling = pooling
        self.rna_to_dna = rna_to_dna

        # ---- Build tokenizer (base) ----
        base_tokenizer = _CodonVocabTokenizer(vocab_file=vocab_file)

        # Wrap tokenizer so tokenizer(seqs, ...) automatically does codon splitting
        self.tokenizer = _MRNAGPTTokenizerWrapper(
            base_tokenizer,
            block_size=block_size,
            rna_to_dna=rna_to_dna,
        )

        # ---- Load checkpoint + build model ----
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        model_args = ckpt.get("model_args", None)
        if model_args is None:
            raise ValueError(
                "Checkpoint must contain 'model_args'. "
                "Please save ckpt with {'model_args': ..., 'model': state_dict}."
            )

        model_args = dict(model_args)
        model_args["block_size"] = int(block_size)

        gptconf = GPTConfig(**model_args)
        self.model = GPT(gptconf)

        state_dict = ckpt.get("model", None)
        if state_dict is None:
            # allow raw state_dict checkpoints too
            state_dict = ckpt

        # Fix DDP/compile prefixes if present
        unwanted_prefix = "_orig_mod."
        for k in list(state_dict.keys()):
            if k.startswith(unwanted_prefix):
                state_dict[k[len(unwanted_prefix) :]] = state_dict.pop(k)

        self.model.load_state_dict(state_dict, strict=True)

        # Expose config for downstream (hidden size inference, etc.)
        self.config = gptconf

    @property
    def hidden_size(self) -> int:
        # GPTConfig typically uses n_embd
        return int(getattr(self.config, "n_embd"))

    def tokenize(self, sequences: List[str], device: torch.device) -> Dict[str, torch.Tensor]:
        """
        Optional: some pipelines may call encoder.tokenize() directly.
        Keep consistent with wrapper behavior.
        """
        out = self.tokenizer(
            sequences,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=int(self.model.config.block_size),
            return_attention_mask=True,
            add_special_tokens=True,
        )
        return {k: v.to(device) for k, v in out.items()}

    def encode(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> ModelOutput:
        """
        Run the transformer and return hidden states before lm_head.
        We intentionally do NOT compute logits here.
        """
        idx = input_ids
        device = idx.device
        b, t = idx.size()

        # Safety truncate (should be handled by tokenizer max_length, but keep it)
        if t > self.model.config.block_size:
            idx = idx[:, : self.model.config.block_size]
            attention_mask = attention_mask[:, : self.model.config.block_size]
            b, t = idx.size()

        # Manual forward (to get hidden states)
        pos = torch.arange(0, t, dtype=torch.long, device=device)

        tok_emb = self.model.transformer.wte(idx)              # [B, L, H]
        pos_emb = self.model.transformer.wpe(pos)              # [L, H]
        x = self.model.transformer.drop(tok_emb + pos_emb)     # [B, L, H]
        for block in self.model.transformer.h:
            x = block(x)
        x = self.model.transformer.ln_f(x)                     # [B, L, H]

        token_embeddings = x

        if self.pooling == "cls":
            embeddings = token_embeddings[:, 0, :]
        else:
            # Mean pool over non-pad tokens using attention_mask
            mask = attention_mask.unsqueeze(-1).float()        # [B, L, 1]
            denom = mask.sum(dim=1).clamp(min=1.0)             # [B, 1]
            embeddings = (token_embeddings * mask).sum(dim=1) / denom

        return ModelOutput(embeddings=embeddings, token_embeddings=token_embeddings)
