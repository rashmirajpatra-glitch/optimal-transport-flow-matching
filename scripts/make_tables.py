#!/usr/bin/env python
"""Compute data-space coupling (transport) cost tables.

For each target, loads a trained rf_random model's config, samples batches, applies
each coupling, and records the mean squared transport cost. This measures the COUPLING
cost (data space), NOT the learned trajectory — kept separate per Phase 7.

Usage: py scripts/make_tables.py [--targets eight_gaussians,checkerboard]
"""

from __future__ import annotations

import argparse
import csv
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ot_rf.data import get_target, source_gaussian
from ot_rf.coupling import couple

TABLE_DIR = "results/tables"
CKPT_ROOT = "checkpoints"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--targets", default="eight_gaussians,checkerboard,two_moons,two_gaussians,gaussian")
    p.add_argument("--n", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def main():
    args = parse_args()
    targets = args.targets.split(",")
    os.makedirs(TABLE_DIR, exist_ok=True)
    out = os.path.join(TABLE_DIR, "transport_cost.csv")
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["target", "method", "coupling_cost", "note"])
        for t in targets:
            ck = os.path.join(CKPT_ROOT, t, "rf_random", "seed0", "ckpt_final.pt")
            if not os.path.exists(ck):
                w.writerow([t, "", "", "skipped: no rf_random ckpt"])
                continue
            mc = torch.load(ck, map_location="cpu", weights_only=False)["cfg"]
            target_fn = get_target(mc["target"])
            g = torch.Generator().manual_seed(args.seed)
            x0 = source_gaussian(args.n, mc["dim"], generator=g)
            x1 = target_fn(args.n, mc["dim"], generator=g)
            for method in ("random", "exact_ot", "sinkhorn"):
                _, x1p = couple(x0, x1, method)
                cost = float(((x0 - x1p) ** 2).sum(-1).mean())
                w.writerow([t, method, round(cost, 6),
                            "data-space coupling cost (NOT learned straightness)"])
            print(f"[transport] {t} done")
    print("wrote", out)


if __name__ == "__main__":
    main()
