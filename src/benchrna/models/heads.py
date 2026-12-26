from __future__ import annotations

import torch


class LayerNormHead(torch.nn.Module):
    """Apply LayerNorm on the last hidden dimension before a prediction head."""

    def __init__(self, in_dim: int, head: torch.nn.Module):
        super().__init__()
        self.norm = torch.nn.LayerNorm(in_dim)
        self.head = head

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.norm(x))


class LinearHead(torch.nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.proj = torch.nn.Linear(in_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class TwoLayerMLPHead(torch.nn.Module):
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        hidden_dim: int | None = None,
        activation: str = "gelu",
        dropout: float = 0.1,
    ):
        super().__init__()
        h = int(hidden_dim or in_dim)
        act = str(activation).lower().strip()
        if act == "gelu":
            act_layer = torch.nn.GELU()
        elif act == "relu":
            act_layer = torch.nn.ReLU()
        else:
            raise ValueError(f"Unsupported mlp activation={activation}, use 'gelu' or 'relu'")

        self.net = torch.nn.Sequential(
            torch.nn.Linear(in_dim, h),
            act_layer,
            torch.nn.Dropout(float(dropout)),
            torch.nn.Linear(h, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CNNHead(torch.nn.Module):
    """Simple 1D-conv head over sequence axis; also supports [B,H] by treating length=1."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        hidden_channels: int | None = None,
        kernel_size: int = 3,
        activation: str = "gelu",
        dropout: float = 0.1,
    ):
        super().__init__()
        h = int(hidden_channels or in_dim)
        k = int(kernel_size)
        if k <= 0:
            raise ValueError("cnn kernel_size must be positive")
        padding = k // 2

        act = str(activation).lower().strip()
        if act == "gelu":
            act_layer = torch.nn.GELU()
        elif act == "relu":
            act_layer = torch.nn.ReLU()
        else:
            raise ValueError(f"Unsupported cnn activation={activation}, use 'gelu' or 'relu'")

        self.conv1 = torch.nn.Conv1d(in_dim, h, kernel_size=k, padding=padding)
        self.act = act_layer
        self.drop = torch.nn.Dropout(float(dropout))
        self.conv2 = torch.nn.Conv1d(h, out_dim, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        squeeze_seq = False
        if x.dim() == 2:  # [B,H]
            x = x.unsqueeze(1)
            squeeze_seq = True

        # [B,L,H] -> [B,H,L]
        y = x.transpose(1, 2)
        y = self.conv1(y)
        y = self.act(y)
        y = self.drop(y)
        y = self.conv2(y)
        # [B,out_dim,L] -> [B,L,out_dim]
        y = y.transpose(1, 2)

        if squeeze_seq:
            y = y.squeeze(1)
        return y


class KANLayer(torch.nn.Module):
    """A lightweight RBF-basis KAN-style layer."""

    def __init__(self, in_dim: int, out_dim: int, num_basis: int = 8):
        super().__init__()
        b = int(num_basis)
        if b <= 0:
            raise ValueError("kan num_basis must be positive")

        centers = torch.linspace(-3.0, 3.0, b).view(1, 1, b).repeat(1, in_dim, 1)
        self.centers = torch.nn.Parameter(centers)
        self.log_width = torch.nn.Parameter(torch.zeros(1, in_dim, b))
        self.weight = torch.nn.Parameter(torch.empty(out_dim, in_dim, b))
        self.bias = torch.nn.Parameter(torch.zeros(out_dim))
        torch.nn.init.xavier_uniform_(self.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [..., in_dim]
        z = x.unsqueeze(-1)
        c = self.centers
        w = torch.exp(self.log_width).clamp(min=1e-3)
        phi = torch.exp(-((z - c) ** 2) / (2.0 * (w ** 2)))
        out = torch.einsum("...ib,oib->...o", phi, self.weight) + self.bias
        return out


class KANHead(torch.nn.Module):
    """Two-layer KAN-style head using RBF basis expansions."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        hidden_dim: int | None = None,
        num_basis: int = 8,
        activation: str = "gelu",
        dropout: float = 0.1,
    ):
        super().__init__()
        h = int(hidden_dim or in_dim)
        self.layer1 = KANLayer(in_dim, h, num_basis=num_basis)

        act = str(activation).lower().strip()
        if act == "gelu":
            self.act = torch.nn.GELU()
        elif act == "relu":
            self.act = torch.nn.ReLU()
        else:
            raise ValueError(f"Unsupported kan activation={activation}, use 'gelu' or 'relu'")

        self.drop = torch.nn.Dropout(float(dropout))
        self.layer2 = KANLayer(h, out_dim, num_basis=num_basis)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.layer1(x)
        y = self.act(y)
        y = self.drop(y)
        y = self.layer2(y)
        return y


class BilinearPairHead(torch.nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        self.W = torch.nn.Parameter(torch.empty(hidden_size, hidden_size))
        torch.nn.init.xavier_uniform_(self.W)

    def forward(self, token_emb: torch.Tensor) -> torch.Tensor:
        # token_emb: [B,L,H]
        xW = token_emb @ self.W
        logits = xW @ token_emb.transpose(1, 2)  # [B,L,L]
        return 0.5 * (logits + logits.transpose(1, 2))


class BilinearPairHeadMC(torch.nn.Module):
    def __init__(self, hidden_size: int, num_classes: int):
        super().__init__()
        self.num_classes = num_classes
        self.W = torch.nn.Parameter(torch.empty(num_classes, hidden_size, hidden_size))
        torch.nn.init.xavier_uniform_(self.W)

    def forward(self, token_emb: torch.Tensor) -> torch.Tensor:
        # token_emb: [B,L,H]
        # logits_c: h_i^T W[c] h_j
        B, L, H = token_emb.shape
        logits = []
        for c in range(self.num_classes):
            xW = token_emb @ self.W[c]  # [B,L,H]
            logit_c = xW @ token_emb.transpose(1, 2)  # [B,L,L]
            logits.append(logit_c)
        out = torch.stack(logits, dim=-1)  # [B,L,L,C]
        return out
