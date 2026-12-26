from __future__ import annotations

from typing import Literal, List, Union, Any
import torch

from benchrna.models.base import BaseEncoder, ModelOutput
from benchrna.core.registry import register_model

POOL = Literal["cls", "mean"]


class Evo2TokenizerWrapper:
    """
    Wrap Evo2's CharLevelTokenizer into a HF-like callable tokenizer so the existing
    train.py collator can keep working without modification.

    Expected by current pipeline:
      - tokenizer(sequences, return_tensors="pt", padding=True, truncation=True,
                  max_length=..., return_attention_mask=True,
                  return_offsets_mapping=True/False)
      - tokenizer.convert_ids_to_tokens(...)
      - tokenizer.pad_token_id

    Assumption:
      Evo2 tokenizer is char-level, so token i corresponds to nucleotide i.
    """

    def __init__(self, raw_tokenizer, rna_to_dna: bool = True):
        self.raw_tokenizer = raw_tokenizer
        self.rna_to_dna = rna_to_dna

        # safest default for manual padding
        self.pad_token_id = 0
        self.pad_token = "[PAD]"

        # optional compatibility attrs
        self.cls_token_id = None
        self.sep_token_id = None
        self.bos_token_id = None
        self.eos_token_id = None

    def _normalize_seq(self, s: str) -> str:
        s = s.upper()
        if self.rna_to_dna:
            s = s.replace("U", "T")
        return s

    def tokenize(self, sequence: str) -> List[int]:
        seq = self._normalize_seq(sequence)
        toks = self.raw_tokenizer.tokenize(seq)
        # ensure plain list[int]
        if torch.is_tensor(toks):
            toks = toks.tolist()
        return list(toks)

    def convert_ids_to_tokens(self, ids: Union[List[int], torch.Tensor]) -> List[str]:
        """
        Best-effort reverse mapping. Current train.py mainly uses this as a fallback
        when offset_mapping is absent. Since we provide offset_mapping, this method
        is mostly for compatibility.
        """
        if torch.is_tensor(ids):
            ids = ids.tolist()

        # Try common reverse-map styles
        if hasattr(self.raw_tokenizer, "id_to_token"):
            fn = getattr(self.raw_tokenizer, "id_to_token")
            try:
                return [str(fn(i)) for i in ids]
            except Exception:
                pass

        if hasattr(self.raw_tokenizer, "decoder"):
            dec = getattr(self.raw_tokenizer, "decoder")
            if isinstance(dec, dict):
                return [str(dec.get(i, "[UNK]")) for i in ids]

        if hasattr(self.raw_tokenizer, "vocab"):
            vocab = getattr(self.raw_tokenizer, "vocab")
            if isinstance(vocab, dict):
                inv = {v: k for k, v in vocab.items()}
                return [str(inv.get(i, "[UNK]")) for i in ids]

        # fallback
        return [str(i) for i in ids]

    def __call__(
        self,
        sequences: Union[str, List[str]],
        return_tensors: str = "pt",
        padding: bool = True,
        truncation: bool = True,
        max_length: int | None = None,
        return_attention_mask: bool = True,
        return_offsets_mapping: bool = False,
        **kwargs,
    ) -> dict[str, Any]:
        if isinstance(sequences, str):
            sequences = [sequences]

        token_lists: List[List[int]] = []
        offset_lists: List[List[tuple[int, int]]] = []

        for seq in sequences:
            seq = self._normalize_seq(seq)
            ids = self.raw_tokenizer.tokenize(seq)

            if torch.is_tensor(ids):
                ids = ids.tolist()
            ids = list(ids)

            if truncation and max_length is not None:
                ids = ids[:max_length]
                seq = seq[:max_length]

            token_lists.append(ids)

            if return_offsets_mapping:
                # char-level tokenizer => 1 token per nucleotide/character
                offsets = [(i, i + 1) for i in range(len(ids))]
                offset_lists.append(offsets)

        max_len = max((len(x) for x in token_lists), default=0)

        padded_ids: List[List[int]] = []
        attention_masks: List[List[int]] = []
        padded_offsets: List[List[tuple[int, int]]] = []

        for i, ids in enumerate(token_lists):
            cur_len = len(ids)
            pad_n = max_len - cur_len if padding else 0

            padded_ids.append(ids + [self.pad_token_id] * pad_n)

            if return_attention_mask:
                attention_masks.append([1] * cur_len + [0] * pad_n)

            if return_offsets_mapping:
                offsets = offset_lists[i] + [(0, 0)] * pad_n
                padded_offsets.append(offsets)

        out: dict[str, Any] = {}

        if return_tensors == "pt":
            out["input_ids"] = torch.tensor(padded_ids, dtype=torch.long)
            if return_attention_mask:
                out["attention_mask"] = torch.tensor(attention_masks, dtype=torch.long)
            if return_offsets_mapping:
                out["offset_mapping"] = torch.tensor(padded_offsets, dtype=torch.long)
        else:
            out["input_ids"] = padded_ids
            if return_attention_mask:
                out["attention_mask"] = attention_masks
            if return_offsets_mapping:
                out["offset_mapping"] = padded_offsets

        return out


@register_model("evo2")
class Evo2Encoder(BaseEncoder):
    def __init__(
        self,
        model_name: str = "evo2_7b_base",
        max_len: int = 1024,
        pooling: POOL = "mean",
        layer_name: str = "blocks.28.mlp.l3",
        rna_to_dna: bool = True,
        device: str | None = None,
    ):
        super().__init__()
        from evo2 import Evo2

        self.max_len = max_len
        self.pooling = pooling
        self.layer_name = layer_name
        self.rna_to_dna = rna_to_dna
        self.device_str = device

        # official Evo2 path
        self.encoder = Evo2(model_name)

        # raw tokenizer from Evo2
        self.raw_tokenizer = self.encoder.tokenizer

        # HF-like wrapper for current train.py collator
        self.tokenizer = Evo2TokenizerWrapper(
            self.raw_tokenizer,
            rna_to_dna=rna_to_dna,
        )

        # ---- config shim so cli.py can infer hidden size ----
        self.config = type("Evo2ConfigShim", (), {})()

        hidden_size = None

        # try a few likely locations first
        for obj in [
            getattr(self.encoder, "model", None),
            self.encoder,
        ]:
            if obj is None:
                continue
            for attr in ["hidden_size", "d_model", "n_embd", "dim"]:
                if hasattr(obj, attr):
                    hidden_size = getattr(obj, attr)
                    break
            if hidden_size is not None:
                break

        # fallback for evo2_7b_base
        if hidden_size is None:
            hidden_size = 4096

        self.config.hidden_size = int(hidden_size)

    def _normalize_seq(self, s: str) -> str:
        s = s.upper()
        if self.rna_to_dna:
            s = s.replace("U", "T")
        return s

    def tokenize(self, sequences, device):
        out = self.tokenizer(
            sequences,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_len,
            return_attention_mask=True,
            return_offsets_mapping=False,
        )
        return {
            k: (v.to(device) if torch.is_tensor(v) else v)
            for k, v in out.items()
        }

    def encode(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> ModelOutput:
        """
        Return:
          embeddings: [B, H]
          token_embeddings: [B, L, H]
        """
        outputs, embeddings = self.encoder(
            input_ids,
            return_embeddings=True,
            layer_names=[self.layer_name],
        )

        h = embeddings[self.layer_name].float()  # [B, L, H]

        if self.pooling == "cls":
            emb = h[:, 0, :]
        elif self.pooling == "mean":
            mask = attention_mask.unsqueeze(-1).to(h.dtype)
            emb = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        else:
            raise ValueError(f"Unknown pooling: {self.pooling}")

        return ModelOutput(
            embeddings=emb,
            token_embeddings=h,
        )
