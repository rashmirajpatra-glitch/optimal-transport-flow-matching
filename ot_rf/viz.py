"""Automatic figure generation (Phase 9).

Produces, for a given target, figures under results/figures/:
  - pairing_<target>_<method>.png       : random vs OT coupling scatter
  - trajectories_<target>_<method>.png  : learned trajectories
  - straightness_<target>.png           : arc/chord ratio per method
  - curvature_<target>.png              : curvature per method
  - distmatch_<target>_<method>.png     : generated vs true scatter
  - quality_vs_nfe_<target>.png         : MMD & SW2 vs NFE
  - runtime_vs_quality_<target>.png     : sample time vs MMD
"""

from __future__ import annotations

import os

import numpy as np
import torch

import matplotlib

matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt

from .coupling import couple
from .data import get_target, source_gaussian
from .sampling import sample_trajectories


def _save(fig, fig_dir, name):
    os.makedirs(fig_dir, exist_ok=True)
    path = os.path.join(fig_dir, name)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return path


def pairing_figure(target: str, fig_dir: str, n: int = 256, seed: int = 0):
    """Random vs exact-OT pairing for one batch."""
    target_fn = get_target(target)
    g = torch.Generator().manual_seed(seed)
    x0 = source_gaussian(n, 2, generator=g)
    x1 = target_fn(n, 2, generator=g)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax in axes:
        ax.scatter(x1[:, 0], x1[:, 1], s=8, c="#999", label="X1 (target)")
        ax.scatter(x0[:, 0], x0[:, 1], s=8, c="#36c", label="X0 (source)")
        ax.set_aspect("equal")
    # random lines
    _, x1r = couple(x0, x1, "random", generator=torch.Generator().manual_seed(seed))
    for i in range(min(n, 60)):
        axes[1].plot([x0[i, 0], x1r[i, 0]], [x0[i, 1], x1r[i, 1]], c="#f80", lw=0.6, alpha=0.7)
    _, x1o = couple(x0, x1, "exact_ot")
    for i in range(min(n, 60)):
        axes[2].plot([x0[i, 0], x1o[i, 0]], [x0[i, 1], x1o[i, 1]], c="#0a0", lw=0.6, alpha=0.7)
    axes[0].set_title("Source & Target (uncoupled)")
    axes[1].set_title("Random coupling")
    axes[2].set_title("Exact OT coupling")
    axes[0].legend(fontsize=8)
    fig.suptitle(f"Pairing: {target}")
    return _save(fig, fig_dir, f"pairing_{target}.png")


def trajectory_figure(model, target: str, fig_dir: str, n_steps: int = 16, n: int = 200,
                      seed: int = 0, device: str = "cpu"):
    """Learned trajectories for a trained model."""
    g = torch.Generator().manual_seed(seed)
    x0 = source_gaussian(n, 2, generator=g).to(device)
    x_final, traj, nfe = sample_trajectories(model, x0, n_steps=n_steps, record_all=True)
    traj = traj.detach().cpu().numpy()
    fig, ax = plt.subplots(figsize=(6, 6))
    for i in range(min(n, 80)):
        ax.plot(traj[:, i, 0], traj[:, i, 1], c="#36c", lw=0.4, alpha=0.5)
    ax.scatter(traj[0, :, 0], traj[0, :, 1], s=10, c="#36c", label="X0")
    ax.scatter(traj[-1, :, 0], traj[-1, :, 1], s=10, c="#f80", label="generated")
    ax.set_aspect("equal")
    ax.set_title(f"Learned trajectories: {target}")
    ax.legend()
    return _save(fig, fig_dir, f"trajectories_{target}.png")


def distmatch_figure(model, target: str, fig_dir: str, n: int = 1000, n_steps: int = 1,
                     seed: int = 0, device: str = "cpu"):
    """Generated samples vs true target samples."""
    target_fn = get_target(target)
    g = torch.Generator().manual_seed(seed)
    x0 = source_gaussian(n, 2, generator=g).to(device)
    x_gen, _, _ = sample_trajectories(model, x0, n_steps=n_steps)
    x_gen = x_gen.detach().cpu().numpy()
    x_true = target_fn(n, 2, generator=g).numpy()
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[0].scatter(x_true[:, 0], x_true[:, 1], s=6, c="#36c")
    axes[0].set_title("True target")
    axes[1].scatter(x_gen[:, 0], x_gen[:, 1], s=6, c="#f80")
    axes[1].set_title(f"Generated ({n_steps} step)")
    for ax in axes:
        ax.set_aspect("equal")
        ax.set_xlim(-8, 8)
        ax.set_ylim(-8, 8)
    fig.suptitle(f"Distribution match: {target}")
    return _save(fig, fig_dir, f"distmatch_{target}_step{n_steps}.png")


def bar_figure(table_csv: str, metric_col: str, title: str, fig_dir: str, out_name: str):
    """Bar chart of a metric per method from the aggregated straightness.csv."""
    import csv as _csv
    if not os.path.exists(table_csv):
        return None
    with open(table_csv) as f:
        rows = list(_csv.DictReader(f))
    if not rows:
        return None
    methods = [r["method"] for r in rows]
    vals = [float(r[metric_col]) for r in rows]
    # std column: same name with trailing "_mean" -> "_std"
    std_col = metric_col[:-5] + "_std" if metric_col.endswith("_mean") else metric_col + "_std"
    stds = [float(r.get(std_col) or 0) for r in rows]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(methods, vals, yerr=stds, capsize=4, color="#36c")
    ax.set_title(title)
    ax.set_ylabel(metric_col)
    ax.tick_params(axis="x", rotation=30)
    return _save(fig, fig_dir, out_name)


def quality_vs_nfe_figure(summary_by_nfe_csv: str, target: str, fig_dir: str):
    """MMD and SW2 vs NFE for all methods of a target."""
    import csv as _csv
    if not os.path.exists(summary_by_nfe_csv):
        return None
    with open(summary_by_nfe_csv) as f:
        rows = [r for r in _csv.DictReader(f) if r["target"] == target]
    if not rows:
        return None
    methods = sorted({r["method"] for r in rows})
    nfe_vals = ["1", "2", "4", "8", "16"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for m in methods:
        mrows = [r for r in rows if r["method"] == m]
        mrows.sort(key=lambda r: int(r["nfe"]))
        xs = [int(r["nfe"]) for r in mrows]
        axes[0].plot(xs, [float(r["mmd2_mean"]) for r in mrows], marker="o", label=m)
        axes[1].plot(xs, [float(r["sw2_mean"]) for r in mrows], marker="o", label=m)
    for ax, ttl in zip(axes, ["MMD^2 vs NFE", "Sliced W2 vs NFE"]):
        ax.set_xlabel("NFE")
        ax.set_ylabel("error (lower better)")
        ax.set_title(ttl)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.legend(fontsize=7)
    fig.suptitle(f"Quality vs NFE: {target}")
    return _save(fig, fig_dir, f"quality_vs_nfe_{target}.png")


def runtime_vs_quality_figure(summary_by_nfe_csv: str, target: str, fig_dir: str):
    import csv as _csv
    if not os.path.exists(summary_by_nfe_csv):
        return None
    with open(summary_by_nfe_csv) as f:
        rows = [r for r in _csv.DictReader(f) if r["target"] == target]
    if not rows:
        return None
    fig, ax = plt.subplots(figsize=(7, 5))
    methods = sorted({r["method"] for r in rows})
    for m in methods:
        mrows = [r for r in rows if r["method"] == m]
        xs = [float(r["sample_time_s_mean"]) for r in mrows]
        ys = [float(r["mmd2_mean"]) for r in mrows]
        ax.plot(xs, ys, marker="o", label=m)
    ax.set_xlabel("Sampling time (s) per batch")
    ax.set_ylabel("MMD^2 (lower better)")
    ax.set_yscale("log")
    ax.set_title(f"Runtime vs quality: {target}")
    ax.legend(fontsize=7)
    return _save(fig, fig_dir, f"runtime_vs_quality_{target}.png")
