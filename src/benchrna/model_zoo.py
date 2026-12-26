from __future__ import annotations
from dataclasses import dataclass
from typing import Optional
import torch
from benchrna.models.base import BaseEncoder
from benchrna.models.heads import LinearHead,BilinearPairHead

class EncoderWithHead(torch.nn.Module):
    def __init__(self, encoder: BaseEncoder, head: LinearHead):
        super().__init__()
        self.encoder = encoder
        self.head = head

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        emb = self.encoder.encode(input_ids=input_ids, attention_mask=attention_mask).embeddings
        return self.head(emb)


class PairEncoderWithHead(torch.nn.Module):
    def __init__(self, encoder: BaseEncoder, head: torch.nn.Module):
        super().__init__()
        self.encoder = encoder
        self.head = head

    def forward(self, input_ids1, attn1, input_ids2, attn2):
        e1 = self.encoder.encode(input_ids1, attn1).embeddings
        e2 = self.encoder.encode(input_ids2, attn2).embeddings
        z = torch.cat([e1, e2, (e1 - e2).abs(), e1 * e2], dim=-1)
        return self.head(z)


class EncoderWithTokenHead(torch.nn.Module):
    def __init__(self, encoder: BaseEncoder, head: LinearHead):
        super().__init__()
        self.encoder = encoder
        self.head = head

    def forward(self, input_ids, attention_mask):
        tok = self.encoder.encode(input_ids=input_ids, attention_mask=attention_mask).token_embeddings
        return self.head(tok)  # [B,L,out_dim]

class EncoderWithPairHead(torch.nn.Module):
    def __init__(self, encoder, pair_head):
        super().__init__()
        self.encoder = encoder
        self.pair_head = pair_head

    def forward(self, input_ids, attention_mask):
        out = self.encoder.encode(input_ids=input_ids, attention_mask=attention_mask)
        return self.pair_head(out.token_embeddings)

class EncoderWithPairHeadMC(torch.nn.Module):
    def __init__(self, encoder, pair_head_mc):
        super().__init__()
        self.encoder = encoder
        self.pair_head = pair_head_mc

    def forward(self, input_ids, attention_mask):
        out = self.encoder.encode(input_ids=input_ids, attention_mask=attention_mask)
        return self.pair_head(out.token_embeddings)  # [B,L,L,C]

class EncoderWithTokenThenPairHead(torch.nn.Module):
    """Apply a token-level head before pairwise composition."""

    def __init__(self, encoder: BaseEncoder, token_head: torch.nn.Module, pair_head: torch.nn.Module):
        super().__init__()
        self.encoder = encoder
        self.token_head = token_head
        self.pair_head = pair_head

    def forward(self, input_ids, attention_mask):
        out = self.encoder.encode(input_ids=input_ids, attention_mask=attention_mask)
        tok = self.token_head(out.token_embeddings)
        return self.pair_head(tok)
