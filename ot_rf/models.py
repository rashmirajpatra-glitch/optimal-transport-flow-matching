"""Velocity-field networks for Rectified Flow.

Keeps the architecture fixed across all coupling methods so that comparisons isolate
the effect of the coupling (not capacity). Two MLPs:
  - 'mlp': plain feed-forward with time embedding (paper's MLP toy setup).
  - 'icnn': input-convex neural network (paper's ICNN toy setup), optional.

The model predicts the velocity v(x_t, t) approximating dx_t/dt for the linear
interpolation x_t = (1 - t) x0 + t x1, whose target is dx_t/dt = x1 - x0.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class TimeEmbedding(nn.Module):
    """Sinusoidal time embedding -> MLP, as in score-based / flow models."""

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        # t: (N,) in [0,1]
        half = self.hidden_dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device) / max(half - 1, 1)
        )
        args = t[:, None] * freqs[None, :] * 1000.0
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        return self.net(emb)


class MLPVelocity(nn.Module):
    """Plain MLP velocity field v(x_t, t)."""

    def __init__(self, dim: int = 2, hidden_dim: int = 128, n_layers: int = 3, time_embed_dim: int = 128):
        super().__init__()
        self.time_embed = TimeEmbedding(time_embed_dim)
        layers = [nn.Linear(dim + time_embed_dim, hidden_dim), nn.SiLU()]
        for _ in range(n_layers - 1):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.SiLU()]
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(hidden_dim, dim)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        temb = self.time_embed(t)
        h = torch.cat([x, temb], dim=-1)
        return self.head(self.body(h))


class ICNNVelocity(nn.Module):
    """Input-convex NN (ICNN) velocity field, following the paper's toy ICNN.

    ICNN: weights to intermediate layers are non-negative; direct convex input map.
    We make it convex in x by parameterising intermediate weights as softplus(w).
    """

    def __init__(self, dim: int = 2, hidden_dim: int = 128, n_layers: int = 3, time_embed_dim: int = 128):
        super().__init__()
        self.time_embed = TimeEmbedding(time_embed_dim)
        self.n_layers = n_layers
        self.dim = dim
        # time branch (can be arbitrary, non-convex)
        self.time_lin = nn.Linear(time_embed_dim, hidden_dim)
        # convex branch: direct W x (can be any sign) then non-neg weights
        self.direct = nn.Linear(dim, hidden_dim)
        self.Wz = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim, bias=False) for _ in range(n_layers - 1)])
        self.wx = nn.ModuleList([nn.Linear(dim, hidden_dim) for _ in range(n_layers - 1)])
        self.head = nn.Linear(hidden_dim, dim)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        temb = self.time_embed(t)
        tfeat = F.silu(self.time_lin(temb))
        z = F.silu(self.direct(x) + tfeat)
        for i in range(self.n_layers - 1):
            w = F.softplus(self.Wz[i].weight)  # non-negative
            z = F.silu(F.linear(z, w) + self.wx[i](x) + tfeat)
        return self.head(z)


def make_model(arch: str, dim: int = 2, hidden_dim: int = 128) -> nn.Module:
    if arch == "mlp":
        return MLPVelocity(dim=dim, hidden_dim=hidden_dim)
    if arch == "icnn":
        return ICNNVelocity(dim=dim, hidden_dim=hidden_dim)
    raise ValueError(f"Unknown arch '{arch}' (use 'mlp' or 'icnn').")
