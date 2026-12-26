# benchrna/models/nuwa_encoder.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, List, Dict, Any, Optional

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import BertProcessing
from transformers import PreTrainedTokenizerFast, BertConfig, BertModel

from benchrna.models.base import BaseEncoder, ModelOutput
from benchrna.core.registry import register_model

POOL = Literal["cls", "mean"]

def build_nuwa_tokenizer() -> PreTrainedTokenizerFast:
    lst_ele = list("AUGC")
    lst_voc = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
    for a1 in lst_ele:
        for a2 in lst_ele:
            for a3 in lst_ele:
                lst_voc.append(f"{a1}{a2}{a3}")
    dic_voc = dict(zip(lst_voc, range(len(lst_voc))))

    tk = Tokenizer(WordLevel(vocab=dic_voc, unk_token="[UNK]"))
    tk.add_special_tokens(["[PAD]", "[CLS]", "[UNK]", "[SEP]", "[MASK]"])
    tk.pre_tokenizer = Whitespace()
    tk.post_processor = BertProcessing(
        ("[SEP]", dic_voc["[SEP]"]),
        ("[CLS]", dic_voc["[CLS]"]),
    )

    return PreTrainedTokenizerFast(
        tokenizer_object=tk,
        do_lower_case=False,
        clean_text=False,
        tokenize_chinese_chars=False,
        strip_accents=False,
        unk_token="[UNK]",
        sep_token="[SEP]",
        pad_token="[PAD]",
        cls_token="[CLS]",
        mask_token="[MASK]",
    )

def to_kmers(seq: str, k: int = 3, stride: int = 1, rna_to_dna: bool = False) -> str:
    # BEACON sequences may include T; NUWA vocab uses A/U/G/C.
    s = seq.strip().upper()
    if rna_to_dna:
        # optional DNA alphabet conversion
        s = s.replace("U", "T")
    else:
        s = s.replace("T", "U")

    # keep only AUGC (drop others to UNK-ish behavior)
    # you can also choose to map N->A, etc. Here we keep as-is; non-AUGC kmers become [UNK]
    toks = []
    L = len(s)
    if L < k:
        return ""  # will become just [CLS][SEP] after processing

    for i in range(0, L - k + 1, stride):
        toks.append(s[i : i + k])
    return " ".join(toks)

class _NuwaTokenizerWrapper:
    """
    Adapt the tokenizer to collate_fn:
    tokenizer(seqs: List[str], return_tensors="pt", padding=True, truncation=True, max_length=...)
    """
    def __init__(self, inner: PreTrainedTokenizerFast, k: int, stride: int, rna_to_dna: bool):
        self.inner = inner
        self.k = k
        self.stride = stride
        self.rna_to_dna = rna_to_dna

        # expose common attributes used elsewhere
        self.pad_token_id = inner.pad_token_id
        self.cls_token_id = inner.cls_token_id
        self.sep_token_id = inner.sep_token_id
        self.mask_token_id = inner.mask_token_id

    def __call__(self, sequences: List[str], **kwargs):
        kmers = [to_kmers(s, k=self.k, stride=self.stride, rna_to_dna=self.rna_to_dna) for s in sequences]
        return self.inner(kmers, **kwargs)

@register_model("nuwa")
class NUWAEncoder(BaseEncoder):
    """
    Encoder for NUWA-style CodonBERT (3-mer WordLevel vocab).
    Loads from local ckpt_path (no HF hub required).
    """
    def __init__(
        self,
        ckpt_path: str,
        max_len: int = 512,
        pooling: POOL = "mean",
        kmer: int = 3,
        stride: int = 1,
        rna_to_dna: bool = False,
    ):
        super().__init__()
        self.max_len = max_len
        self.pooling = pooling

        base_tokenizer = build_nuwa_tokenizer()
        self.tokenizer = _NuwaTokenizerWrapper(base_tokenizer, k=kmer, stride=stride, rna_to_dna=rna_to_dna)

        # load config/model from local path
        # expects ckpt_path contains config.json + pytorch_model.bin (HF-style save)
        config = BertConfig.from_pretrained(ckpt_path)
        # make sure pad token id exists
        if getattr(config, "pad_token_id", None) is None:
            config.pad_token_id = base_tokenizer.pad_token_id

        self.encoder = BertModel.from_pretrained(ckpt_path, config=config)

    @torch.no_grad()
    def encode(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> ModelOutput:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
        tok = out.last_hidden_state  # [B,L,H]

        if self.pooling == "cls":
            emb = tok[:, 0]  # [CLS]
        else:
            # mean pool over valid tokens
            mask = attention_mask.unsqueeze(-1).to(tok.dtype)  # [B,L,1]
            summed = (tok * mask).sum(dim=1)
            denom = mask.sum(dim=1).clamp(min=1.0)
            emb = summed / denom

        return ModelOutput(embeddings=emb, token_embeddings=tok)
