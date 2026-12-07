#!/usr/bin/env python
"""Generate all Phase-9 figures from checkpoints + aggregated tables.

Usage: py scripts/make_figures.py [--targets eight_gaussians,checkerboard] [--profile quick]
"""

from __future__ import annotations

import argparse
import glob
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ot_rf.models import make_model
from ot_rf.profiles import get_profile
from ot_rf.viz import (
    distmatch_figure,
    pairing_figure,
    quality_vs_nfe_figure,
    runtime_vs_quality_figure,
    trajectory_figure,
)

FIG_DIR = "results/figures"
TABLE_DIR = "results/tables"
CKPT_ROOT = "checkpoints"


def load_final_model(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    mc = ck["cfg"]
    m = make_model(mc["arch"], mc["dim"], mc["hidden_dim"]).to(device)
    m.load_state_dict(ck["model"])
    m.eval()
    return m


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--targets", default="eight_gaussians,checkerboard,two_moons")
    p.add_argument("--profile", default="quick")
    p.add_argument("--device", default="cpu")
    return p.parse_args()


def main():
    args = parse_args()
    targets = args.targets.split(",")
    os.makedirs(FIG_DIR, exist_ok=True)
    nfe = get_profile(args.profile)["nfe_list"]

    for t in targets:
        print(f"[figs] {t}")
        # pairing figure (data-space, no model needed)
        try:
            pairing_figure(t, FIG_DIR)
        except Exception as e:
            print(f"  [skip] pairing: {e}")

        # per-method model figures
        for m in ("rf_random", "rf_exact_ot", "rf_sinkhorn", "reflow", "reflow_ot"):
            ck_path = os.path.join(CKPT_ROOT, t, m, "seed0", "ckpt_final.pt")
            if not os.path.exists(ck_path):
                continue
            try:
                model = load_final_model(ck_path, args.device)
                trajectory_figure(model, f"{t}_{m}", FIG_DIR, n_steps=16, device=args.device)
                distmatch_figure(model, f"{t}_{m}", FIG_DIR, n_steps=1, device=args.device)
            except Exception as e:
                print(f"  [skip] {m}: {e}")

        # aggregate figures (need tables)
        summary_csv = os.path.join(TABLE_DIR, "summary_by_nfe.csv")
        if os.path.exists(summary_csv):
            quality_vs_nfe_figure(summary_csv, t, FIG_DIR)
            runtime_vs_quality_figure(summary_csv, t, FIG_DIR)

    # cross-method straightness/curvature bars per target
    import csv as _csv
    from ot_rf.viz import bar_figure
    st_csv = os.path.join(TABLE_DIR, "straightness.csv")
    if os.path.exists(st_csv):
        with open(st_csv) as f:
            rows = list(_csv.DictReader(f))
        targets_present = sorted({r["target"] for r in rows})
        for t in targets_present:
            # write a per-target temp table then bar it
            trows = [r for r in rows if r["target"] == t]
            tmp = os.path.join(TABLE_DIR, f"_tmp_straight_{t}.csv")
            with open(tmp, "w", newline="") as f:
                w = _csv.DictWriter(f, fieldnames=list(trows[0].keys()))
                w.writeheader()
                w.writerows(trows)
            bar_figure(tmp, "straightness_mean",
                       f"Straightness (arc/chord, lower=straighter): {t}",
                       FIG_DIR, f"straightness_{t}.png")
            bar_figure(tmp, "curvature_mean",
                       f"Curvature (rad, lower=straighter): {t}",
                       FIG_DIR, f"curvature_{t}.png")
            os.remove(tmp)

    print("[figs] done ->", FIG_DIR)


if __name__ == "__main__":
    main()
