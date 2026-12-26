from __future__ import annotations
import torch
import torch.nn.functional as F
from benchrna.tasks.base import Task

class RegressionTask(Task):
    def loss(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        logits = logits.squeeze(-1)
        labels = labels.float().squeeze(-1)
        return F.mse_loss(logits, labels)

    def postprocess(self, logits: torch.Tensor) -> torch.Tensor:
        return logits.squeeze(-1)

class BinaryClsTask(Task):
    def loss(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        labels = labels.float().view(-1)
        logits = logits.view(-1)
        pos_w = getattr(self, "pos_weight", None)
        if pos_w is not None:
            pw = torch.tensor(float(pos_w), dtype=logits.dtype, device=logits.device)
            return F.binary_cross_entropy_with_logits(logits, labels, pos_weight=pw)
        return F.binary_cross_entropy_with_logits(logits, labels)

    def postprocess(self, logits: torch.Tensor) -> torch.Tensor:
        # for AUC we want probability score
        return torch.sigmoid(logits.view(-1))

class MultiClsTask(Task):
    def loss(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        labels = labels.long().view(-1)
        return F.cross_entropy(logits, labels)

    def postprocess(self, logits: torch.Tensor) -> torch.Tensor:
        return torch.softmax(logits, dim=-1)

class MultiTargetRegressionTask(Task):
    def loss(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        # logits: [B, 3], labels: [B, 3]
        logits = logits.float()
        labels = labels.float()
        return F.mse_loss(logits, labels)

    def postprocess(self, logits: torch.Tensor) -> torch.Tensor:
        return logits


class TokenBinaryClsTask(Task):
    """
    logits: [B,L] or [B,L,1]
    labels: [B,L] in {0,1}
    label_mask: [B,L]
    """

    def loss(self, logits, labels, label_mask):
        if logits.dim() == 3 and logits.shape[-1] == 1:
            logits = logits.squeeze(-1)
        labels = labels.float()
        mask = label_mask.bool()
        pos_w = getattr(self, "pos_weight", None)
        if pos_w is not None:
            pw = torch.tensor(float(pos_w), dtype=logits.dtype, device=logits.device)
            return F.binary_cross_entropy_with_logits(logits[mask], labels[mask], pos_weight=pw)
        return F.binary_cross_entropy_with_logits(logits[mask], labels[mask])

    def postprocess(self, logits):
        if logits.dim() == 3 and logits.shape[-1] == 1:
            logits = logits.squeeze(-1)
        return torch.sigmoid(logits)


class TokenMultiClsTask(Task):
    """
    logits: [B,L,C]
    labels: [B,L]
    label_mask: [B,L]
    """

    def loss(self, logits, labels, label_mask):
        B, L, C = logits.shape
        logits = logits.view(B * L, C)
        labels = labels.view(B * L)
        mask = label_mask.view(B * L)
        return F.cross_entropy(logits[mask], labels[mask].long())

    def postprocess(self, logits):
        return torch.softmax(logits, dim=-1)


# backward compatibility alias
TokenClsTask = TokenMultiClsTask


class TokenRegressionTask(Task):
    """
    logits: [B,L,K]
    labels: [B,L,K]
    mask: [B,L]
    """
    def loss(self, logits, labels, label_mask):
        diff = (logits - labels.float()) ** 2
        mask = label_mask.unsqueeze(-1)
        diff = diff * mask
        return diff.sum() / mask.sum().clamp(min=1)

    def postprocess(self, logits):
        return logits

class PairwiseBinaryClsTask(Task):
    def loss(self, logits, labels, mask):
        pos_w = getattr(self, "pos_weight", None)
        if pos_w is not None:
            pw = torch.tensor(float(pos_w), dtype=logits.dtype, device=logits.device)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, labels.float(), reduction="none", pos_weight=pw)
        else:
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, labels.float(), reduction="none")
        return loss.masked_select(mask).mean()

    def postprocess(self, logits):
        return torch.sigmoid(logits)


class PairwiseRegressionTask(Task):
    def loss(self, logits, labels, mask):
        diff = (logits - labels.float()) ** 2
        return diff.masked_select(mask).mean()

    def postprocess(self, logits):
        return logits


# backward compatibility alias
PairwiseBinaryTask = PairwiseBinaryClsTask
