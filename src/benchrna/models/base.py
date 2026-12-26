from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Dict, Any, Tuple
import torch

@dataclass
class ModelOutput:
    embeddings: torch.Tensor  # [B, H]
    token_embeddings: Optional[torch.Tensor] = None  # [B, L, H] if needed

class BaseEncoder(torch.nn.Module):
    def encode(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> ModelOutput:
        raise NotImplementedError
