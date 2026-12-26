from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Any, Optional
import torch
from torch.utils.data import DataLoader
from benchrna.tasks.base import Task

@dataclass
class RecipeConfig:
    name: str
    epochs: int = 5
    batch_size: int = 16
    lr: float = 1e-3
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    num_workers: int = 2
    scheduler: str = "none"      # none | linear | cosine
    warmup_steps: int = 0
    min_lr_ratio: float = 0.0

class Recipe:
    def __init__(self, cfg: RecipeConfig):
        self.cfg = cfg

    def configure(self, model: torch.nn.Module) -> None:
        raise NotImplementedError

    def make_optimizer(self, model: torch.nn.Module) -> torch.optim.Optimizer:
        return torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=self.cfg.lr,
            weight_decay=self.cfg.weight_decay,
        )
