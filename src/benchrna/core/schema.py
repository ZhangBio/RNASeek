from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Dict, Optional, Union, List
import torch

Label = Union[int, float, List[int], List[float]]

@dataclass
class Sample:
    id: str
    sequence: str
    label: Label
    sequence2: Optional[str] = None
    meta: Optional[Dict[str, Any]] = None
    pairs: Optional[List[List[int]]] = None   # 新增# 例如 [[i,j],...]
    matrix: Optional[list] = None
@dataclass
class Batch:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    labels: torch.Tensor
    pair_labels: Optional[torch.Tensor] = None      # 新： [B,L,L]
    pair_mask: Optional[torch.Tensor] = None        # 新： [B,L,L] bool/0-1
