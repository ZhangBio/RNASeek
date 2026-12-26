from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Any, Optional, Tuple
import re
import torch
from benchrna.core.registry import METRICS

@dataclass
class TaskSpec:
    name: str
    task_type: str          # regression | binary_cls | multiclass_cls | token_binary_cls | token_multiclass_cls | token_reg | codon_reg | codon_binary_cls | codon_multiclass_cls | pairwise_binary_cls | pairwise_reg
    metric: str             # pearson | spearman | auc | f1 | acc
    num_classes: Optional[int] = None

def _is_dynamic_metric_name(name: str) -> bool:
    n = str(name).lower().strip()
    if n in {"topk_acc", "p_at_l", "pl", "top_l_precision", "short_l5", "long_l5"}:
        return True
    if re.fullmatch(r"top\d+_acc", n):
        return True
    return False


class Task:
    def __init__(self, spec: TaskSpec):
        self.spec = spec
        if spec.metric not in METRICS and not _is_dynamic_metric_name(spec.metric):
            raise KeyError(f"Unknown metric '{spec.metric}'. Available: {list(METRICS)}")

    def loss(self, logits: torch.Tensor, labels: torch.Tensor,label_mask=None) -> torch.Tensor:
        raise NotImplementedError

    def postprocess(self, logits: torch.Tensor) -> torch.Tensor:
        """Convert logits -> predictions for metric computation."""
        raise NotImplementedError

    def metric(self, y_true, y_pred) -> float:
        if self.spec.metric in METRICS:
            return METRICS[self.spec.metric](y_true, y_pred)
        raise KeyError(f"Dynamic metric '{self.spec.metric}' should be handled by evaluator")
