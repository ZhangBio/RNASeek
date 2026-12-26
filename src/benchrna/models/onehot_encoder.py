from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
import torch

from benchrna.models.base import BaseEncoder, ModelOutput
from benchrna.core.registry import register_model

POOL = Literal["mean", "cls"]


class OneHotTokenizer:
    """Tokenizer-like wrapper producing one-hot base features.

    Returns:
      - input_ids: FloatTensor [B, L, 4]  (A,C,G,T/U)
      - attention_mask: LongTensor [B, L]
      - offset_mapping: LongTensor [B, L, 2] when requested
    """

    def __init__(self, max_len: int = 1024, rna_to_dna: bool = True):
        self.max_len = int(max_len)
        self.rna_to_dna = bool(rna_to_dna)
        self.pad_token_id = 0

    @staticmethod
    def _base_to_idx(ch: str) -> int:
        if ch == "A":
            return 0
        if ch == "C":
            return 1
        if ch == "G":
            return 2
        if ch == "T":
            return 3
        return -1

    def _normalize(self, s: str) -> str:
        s = str(s).strip().upper()
        if self.rna_to_dna:
            s = s.replace("U", "T")
        return s

    def __call__(
        self,
        sequences: List[str],
        return_tensors: str = "pt",
        padding: bool = True,
        truncation: bool = True,
        max_length: Optional[int] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        if max_length is None:
            max_length = self.max_len
        max_length = int(max_length)

        seqs = [self._normalize(s) for s in sequences]
        if truncation:
            seqs = [s[:max_length] for s in seqs]

        lengths = [len(s) for s in seqs]
        Lmax = max(lengths) if lengths else 1
        if not padding:
            Lmax = max(lengths) if lengths else 1

        x = torch.zeros((len(seqs), Lmax, 4), dtype=torch.float32)
        mask = torch.zeros((len(seqs), Lmax), dtype=torch.long)
        want_offsets = bool(kwargs.get("return_offsets_mapping", False))
        offsets = torch.zeros((len(seqs), Lmax, 2), dtype=torch.long) if want_offsets else None
        for i, s in enumerate(seqs):
            L = len(s)
            mask[i, :L] = 1
            for j, ch in enumerate(s):
                idx = self._base_to_idx(ch)
                if idx >= 0:
                    x[i, j, idx] = 1.0
                if offsets is not None:
                    offsets[i, j, 0] = j
                    offsets[i, j, 1] = j + 1

        out = {"input_ids": x, "attention_mask": mask}
        if offsets is not None:
            out["offset_mapping"] = offsets
        return out


@register_model("onehot_encoder")
class OneHotEncoder(BaseEncoder):
    """No-backbone encoder: directly uses one-hot bases as token embeddings.

    This provides a lightweight baseline that can be paired with existing
    linear/MLP/CNN/KAN heads in the same training pipeline.
    """

    def __init__(self, max_len: int = 1024, pooling: POOL = "mean", rna_to_dna: bool = True):
        super().__init__()
        self.max_len = int(max_len)
        self.pooling = pooling
        self.tokenizer = OneHotTokenizer(max_len=max_len, rna_to_dna=rna_to_dna)

        class _Cfg:
            hidden_size = 4

        self.config = _Cfg()

    def tokenize(self, sequences, device):
        out = self.tokenizer(
            list(sequences),
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_len,
        )
        return {k: v.to(device) for k, v in out.items()}

    def encode(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> ModelOutput:
        if input_ids.dim() != 3 or input_ids.size(-1) != 4:
            raise ValueError(f"OneHotEncoder expects [B,L,4], got {tuple(input_ids.shape)}")

        tok = input_ids.float()
        m = attention_mask.float().unsqueeze(-1)

        if self.pooling == "cls":
            emb = tok[:, 0, :]
        else:
            denom = m.sum(dim=1).clamp(min=1.0)
            emb = (tok * m).sum(dim=1) / denom

        return ModelOutput(embeddings=emb, token_embeddings=tok)
