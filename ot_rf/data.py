"""2D toy source and target distributions.

Source is always the standard Gaussian N(0, I) (dim=2), matching the paper's toy
experiments. Targets: standard Gaussian, two-Gaussian mixture, eight-Gaussian
mixture, two-moons, checkerboard.

All samplers are pure functions of (n, generator) so experiments are reproducible
for a fixed torch.Generator seed.
"""

from __future__ import annotations

import math

import torch

TARGETS = ("gaussian", "two_gaussians", "eight_gaussians", "two_moons", "checkerboard")


def source_gaussian(n: int, dim: int = 2, generator: torch.Generator | None = None) -> torch.Tensor:
    """Standard Gaussian source N(0, I)."""
    return torch.randn(n, dim, generator=generator)


def target_gaussian(n: int, dim: int = 2, generator: torch.Generator | None = None) -> torch.Tensor:
    """Target: standard Gaussian N(0, I). (Identical to source; sanity baseline.)"""
    return torch.randn(n, dim, generator=generator)


def target_two_gaussians(n: int, dim: int = 2, generator: torch.Generator | None = None) -> torch.Tensor:
    """Equal mixture of N(-2, 0.5 I) and N(+2, 0.5 I) along x-axis."""
    half = n // 2
    centers = torch.tensor([[-2.0, 0.0], [2.0, 0.0]])
    comp = torch.randint(0, 2, (n,), generator=generator)
    x = torch.randn(n, dim, generator=generator) * math.sqrt(0.5)
    x = x + centers[comp]
    return x


def target_eight_gaussians(n: int, dim: int = 2, generator: torch.Generator | None = None) -> torch.Tensor:
    """Eight Gaussians equally spaced on a circle of radius 4, small variance."""
    centers = torch.stack(
        [4.0 * torch.tensor([math.cos(2 * math.pi * k / 8), math.sin(2 * math.pi * k / 8)]) for k in range(8)]
    )
    comp = torch.randint(0, 8, (n,), generator=generator)
    x = torch.randn(n, dim, generator=generator) * 0.3
    return x + centers[comp]


def target_two_moons(n: int, dim: int = 2, generator: torch.Generator | None = None) -> torch.Tensor:
    """Two moons (classic). Each moon is a semicircle with small Gaussian noise."""
    n1 = n // 2
    n2 = n - n1
    theta1 = torch.rand(n1, generator=generator) * math.pi
    theta2 = torch.rand(n2, generator=generator) * math.pi
    moon1 = torch.stack([torch.cos(theta1), torch.sin(theta1)], dim=1)
    moon2 = torch.stack([1.0 - torch.cos(theta2), 0.5 - torch.sin(theta2)], dim=1)
    x = torch.cat([moon1, moon2], dim=0)
    x = x + 0.05 * torch.randn(n, dim, generator=generator)
    return x


def target_checkerboard(n: int, dim: int = 2, generator: torch.Generator | None = None) -> torch.Tensor:
    """Checkerboard: uniform in squares where floor(x)*floor(y) is even, within [-4,4]^2."""
    # Sample uniform points and reject until enough fall in "even" cells.
    out = []
    while sum(o.shape[0] for o in out) < n:
        m = max(n, 1024)
        cand = (torch.rand(m, 2, generator=generator) * 8.0) - 4.0
        cell = torch.floor(cand)
        keep = ((cell[:, 0] + cell[:, 1]) % 2) == 0
        out.append(cand[keep])
    return torch.cat(out, dim=0)[:n]


def target_two_moons_full(n, dim=2, generator=None):
    return target_two_moons(n, dim, generator)


def get_target(name: str):
    if name not in TARGETS:
        raise ValueError(f"Unknown target '{name}'. Choose from {TARGETS}.")
    return globals()[f"target_{name}"]
