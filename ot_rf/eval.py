"""Evaluation: measure all Phase-7 metrics for a trained model.

Metrics (all independently measured):
  - transport cost of the coupling (data-space, lower is not necessarily straighter),
  - learned trajectory straightness (arc/chord ratio, lower=straighter),
  - learned trajectory curvature (mean turning angle, lower=straighter),
  - MMD^2 and Sliced Wasserstein-2 (distribution matching, lower=better),
  - sampling time per NFE,
  - NFE,
  - peak memory.
"""

from __future__ import annotations

import time

import torch

from .data import get_target, source_gaussian
from .metrics import (
    curvature,
    mmd_squared,
    peak_memory_mb,
    sliced_wasserstein,
    straightness,
)
from .sampling import euler_sample, sample_trajectories


def evaluate_model(model, cfg, nfe_list, eval_samples: int, seed: int,
                   straight_pts: int = 32) -> list[dict]:
    """Return one row per NFE with generation metrics for a trained model."""
    device = cfg.device
    target_fn = get_target(cfg.target)
    g = torch.Generator().manual_seed(seed + 12345)
    x_true = target_fn(eval_samples, cfg.dim, generator=g).to(device)

    rows = []
    for nfe in nfe_list:
        g2 = torch.Generator().manual_seed(seed + 6789)
        x0 = source_gaussian(eval_samples, cfg.dim, generator=g2).to(device)
        model.eval()
        torch.cuda.reset_peak_memory_stats() if device == "cuda" else None
        t0 = time.perf_counter()
        x_gen, used_nfe = euler_sample(model, x0, n_steps=nfe)
        if device == "cuda":
            torch.cuda.synchronize()
        sample_time = time.perf_counter() - t0

        row = {
            "nfe": nfe,
            "used_nfe": used_nfe,
            "sample_time_s": sample_time,
            "mmd2": mmd_squared(x_gen, x_true),
            "sw2": sliced_wasserstein(x_gen, x_true, generator=g),
            "peak_mem_mb": peak_memory_mb(device),
        }
        rows.append(row)
    # straightness / curvature are properties of the learned flow (NFE-independent)
    g3 = torch.Generator().manual_seed(seed + 111)
    x0s = source_gaussian(min(eval_samples, 1000), cfg.dim, generator=g3).to(device)
    straight = straightness(model, x0s, n_points=straight_pts)
    curv = curvature(model, x0s, n_points=straight_pts)
    for r in rows:
        r["straightness_arc_chord"] = straight
        r["curvature_rad"] = curv
    return rows


def transport_cost_table(base_ckpt_dir: str, device: str, n: int = 2000,
                         seed: int = 0) -> dict:
    """Mean squared coupling cost produced by each OT method at pairing time.

    This measures the *coupling* cost (data space), NOT the learned trajectory.
    """
    from .data import source_gaussian
    from .coupling import couple
    ckpt = torch.load(f"{base_ckpt_dir}/ckpt_final.pt", map_location=device, weights_only=False)
    mc = ckpt["cfg"]
    from .data import get_target
    target_fn = get_target(mc["target"])
    g = torch.Generator().manual_seed(seed)
    x0 = source_gaussian(n, mc["dim"], generator=g)
    x1 = target_fn(n, mc["dim"], generator=g)
    out = {}
    for method in ("random", "exact_ot", "sinkhorn"):
        _, x1p = couple(x0, x1, method)
        diff = x0 - x1p
        out[method] = float((diff ** 2).sum(-1).mean())
    return out
