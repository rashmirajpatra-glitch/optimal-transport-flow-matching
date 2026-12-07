"""Scientific evaluation metrics.

Independently measures:
  - transport cost (mean squared pairing cost of the coupling),
  - trajectory straightness / curvature (of the *learned* flow),
  - distribution matching: MMD and Sliced Wasserstein,
  - timing: sampling time, training time, OT time,
  - NFE and peak memory.

NOTE: lower transport cost of the *coupling* does NOT imply better learned
straightness. We measure both separately.
"""

from __future__ import annotations

import math
import time

import numpy as np
import torch


# --------------------------- Transport cost ---------------------------

def mean_squared_transport_cost(x0: torch.Tensor, x1: torch.Tensor) -> float:
    """Mean over the batch of ||x0[i] - x1_paired[i]||^2 for the given pairing."""
    diff = x0 - x1
    return float((diff ** 2).sum(dim=-1).mean())


def batch_transport_cost(x0: torch.Tensor, x1_paired: torch.Tensor) -> float:
    return mean_squared_transport_cost(x0, x1_paired)


# --------------------- Straightness / curvature -----------------------

def straightness(model, x0: torch.Tensor, n_points: int = 32, t_start=0.0, t_end=1.0) -> float:
    """Mean integrated straightness of learned trajectories.

    Straightness = 1 - (arc_length_ratio^-1)? We report the ratio
        arc_length / chord_length  (1.0 = perfectly straight; >1 = curved),
    averaged over samples. Lower is straighter.
    """
    from .sampling import sample_trajectories
    x_final, traj, nfe = sample_trajectories(model, x0, n_steps=n_points - 1,
                                             t_start=t_start, t_end=t_end, record_all=True)
    # traj: (n_points, N, d)
    segs = traj[1:] - traj[:-1]  # (n_points-1, N, d)
    seg_len = segs.norm(dim=-1)  # (n_points-1, N)
    arc = seg_len.sum(dim=0)  # (N,)
    chord = (traj[-1] - traj[0]).norm(dim=-1)  # (N,)
    ratio = (arc / chord.clamp_min(1e-8)).mean()
    return float(ratio)


def curvature(model, x0: torch.Tensor, n_points: int = 32) -> float:
    """Mean discrete turning angle (radians) of learned trajectories. Lower = straighter."""
    from .sampling import sample_trajectories
    x_final, traj, nfe = sample_trajectories(model, x0, n_steps=n_points - 1,
                                             t_start=0.0, t_end=1.0, record_all=True)
    d = traj[1:] - traj[:-1]  # directions
    d_norm = d / d.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    cosang = (d_norm[:-1] * d_norm[1:]).sum(dim=-1).clamp(-1, 1)  # (n_points-2, N)
    angles = torch.arccos(cosang)  # turning angle per interior point
    return float(angles.mean())


# ------------------------- Distribution matching ----------------------

def _median_bandwidth_sq(Z: torch.Tensor) -> float:
    with torch.no_grad():
        Zf = Z.reshape(Z.shape[0], -1)
        # subsample for speed
        n = Zf.shape[0]
        idx = torch.randperm(n, device=Z.device)[: min(n, 1000)]
        Zs = Zf[idx]
        diffs = Zs.unsqueeze(1) - Zs.unsqueeze(0)
        d2 = (diffs ** 2).sum(-1)
        med = d2[d2 > 0].median()
        return float(med) if torch.isfinite(med) and med > 0 else 1.0


def mmd_squared(x: torch.Tensor, y: torch.Tensor, gamma: float | None = None,
                max_n: int = 2000) -> float:
    """Gaussian-kernel MMD^2 between samples x and y (unbiased-ish estimator)."""
    x = x.reshape(x.shape[0], -1)
    y = y.reshape(y.shape[0], -1)
    if x.shape[0] > max_n:
        x = x[torch.randperm(x.shape[0], device=x.device)[:max_n]]
    if y.shape[0] > max_n:
        y = y[torch.randperm(y.shape[0], device=y.device)[:max_n]]
    if gamma is None:
        Z = torch.cat([x, y], dim=0)
        med2 = _median_bandwidth_sq(Z)
        gamma = 1.0 / (2.0 * med2)
    with torch.no_grad():
        def k(a, b):
            diffs = a.unsqueeze(1) - b.unsqueeze(0)
            return torch.exp(-gamma * (diffs ** 2).sum(-1))
        kxx = k(x, x).mean()
        kyy = k(y, y).mean()
        kxy = k(x, y).mean()
        return float(kxx + kyy - 2 * kxy)


def sliced_wasserstein(x: torch.Tensor, y: torch.Tensor, n_projections: int = 128,
                       max_n: int = 2000, generator: torch.Generator | None = None) -> float:
    """Sliced Wasserstein-2 distance (averaged 1D W2 over random projections)."""
    x = x.reshape(x.shape[0], -1)
    y = y.reshape(y.shape[0], -1)
    if x.shape[0] > max_n:
        x = x[torch.randperm(x.shape[0], device=x.device)[:max_n]]
    if y.shape[0] > max_n:
        y = y[torch.randperm(y.shape[0], device=y.device)[:max_n]]
    d = x.shape[1]
    g = generator or torch.Generator(device="cpu")
    total = 0.0
    for _ in range(n_projections):
        theta = torch.randn(d, generator=g, device="cpu").to(x.device)
        theta = theta / theta.norm()
        px = (x @ theta).sort().values
        py = (y @ theta).sort().values
        # both sorted, same length -> W2 between empirical sets
        n = min(px.shape[0], py.shape[0])
        total += float(((px[:n] - py[:n]) ** 2).mean())
    return math.sqrt(total / n_projections)


# ----------------------------- Timing --------------------------------

def time_fn(fn, *args, **kwargs):
    t0 = time.perf_counter()
    out = fn(*args, **kwargs)
    return out, time.perf_counter() - t0


def peak_memory_mb(device: str) -> float:
    if device == "cuda":
        torch.cuda.synchronize()
        return float(torch.cuda.max_memory_allocated() / 1024 ** 2)
    # CPU: best-effort via resource (not peak of process history, but honest note).
    try:
        import resource
        return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
    except Exception:
        return float("nan")
