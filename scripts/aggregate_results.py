#!/usr/bin/env python
"""Aggregate per-run CSVs into comparison tables (mean +/- std across seeds).

Produces results/tables/:
  - summary_by_nfe.csv      : metrics per (target, method, nfe), mean/std over seeds
  - straightness.csv        : straightness/curvature per (target, method)
  - overhead.csv            : train_time, ot_time per (target, method)
  - transport_cost.csv      : coupling cost per method (data-space, NOT learned)

Usage: py scripts/aggregate_results.py [--results_dir results/tables]
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
from collections import defaultdict

import numpy as np


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--results_dir", default="results/tables")
    return p.parse_args()


def load_runs(results_dir):
    """Return {(target, method): [list of per-nfe dicts], ...} and summaries."""
    runs = defaultdict(list)
    summaries = defaultdict(list)
    for path in glob.glob(os.path.join(results_dir, "*_summary.json")):
        base = os.path.basename(path)
        m = re.match(r"(.+)_(rf_\w+|reflow_ot|reflow)_seed(\d+)_summary\.json", base)
        if not m:
            continue
        target, method, seed = m.group(1), m.group(2), int(m.group(3))
        with open(path) as f:
            summaries[(target, method)].append(json.load(f))
        csv_path = path.replace("_summary.json", ".csv")
        if not os.path.exists(csv_path):
            continue
        import csv as _csv
        with open(csv_path) as f:
            rows = list(_csv.DictReader(f))
        for r in rows:
            r["_seed"] = seed
            runs[(target, method)].append(r)
    return runs, summaries


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def main():
    args = parse_args()
    runs, summaries = load_runs(args.results_dir)
    if not runs:
        print("No results found in", args.results_dir)
        return

    metrics = ["straightness_arc_chord", "curvature_rad", "mmd2", "sw2",
               "sample_time_s", "peak_mem_mb"]
    nfe_order = ["1", "2", "4", "8", "16"]

    # --- summary_by_nfe.csv ---
    import csv as _csv
    out_path = os.path.join(args.results_dir, "summary_by_nfe.csv")
    with open(out_path, "w", newline="") as f:
        w = _csv.writer(f)
        header = ["target", "method", "nfe"] + \
                 [f"{m}_mean" for m in metrics] + [f"{m}_std" for m in metrics] + ["n_seeds"]
        w.writerow(header)
        for (target, method), rows in sorted(runs.items()):
            # group by nfe
            by_nfe = defaultdict(list)
            for r in rows:
                by_nfe[r["nfe"]].append(r)
            for nfe in nfe_order:
                if nfe not in by_nfe:
                    continue
                grp = by_nfe[nfe]
                row = [target, method, nfe]
                for m in metrics:
                    vals = np.array([num(g[m]) for g in grp], dtype=float)
                    vals = vals[~np.isnan(vals)]
                    row.append(round(float(vals.mean()), 6) if len(vals) else "")
                for m in metrics:
                    vals = np.array([num(g[m]) for g in grp], dtype=float)
                    vals = vals[~np.isnan(vals)]
                    row.append(round(float(vals.std(ddof=1)), 6) if len(vals) > 1 else 0.0)
                row.append(len(grp))
                w.writerow(row)
    print("wrote", out_path)

    # --- straightness.csv (NFE-independent; take unique value per run) ---
    out_path = os.path.join(args.results_dir, "straightness.csv")
    with open(out_path, "w", newline="") as f:
        w = _csv.writer(f)
        w.writerow(["target", "method", "straightness_mean", "straightness_std",
                    "curvature_mean", "curvature_std", "n_seeds"])
        for (target, method), rows in sorted(runs.items()):
            per_seed = defaultdict(list)
            for r in rows:
                per_seed[r["_seed"]].append(r)
            st = [float(v[0]["straightness_arc_chord"]) for v in per_seed.values()]
            cv = [float(v[0]["curvature_rad"]) for v in per_seed.values()]
            w.writerow([target, method, round(np.mean(st), 6),
                        round(np.std(st, ddof=1), 6) if len(st) > 1 else 0.0,
                        round(np.mean(cv), 6),
                        round(np.std(cv, ddof=1), 6) if len(cv) > 1 else 0.0,
                        len(st)])
    print("wrote", out_path)

    # --- overhead.csv ---
    out_path = os.path.join(args.results_dir, "overhead.csv")
    with open(out_path, "w", newline="") as f:
        w = _csv.writer(f)
        w.writerow(["target", "method", "train_time_s_mean", "train_time_s_std",
                    "ot_time_s_mean", "ot_time_s_std", "steps", "batch_size", "n_seeds"])
        for (target, method), sm in sorted(summaries.items()):
            tt = [s["train_time_s"] for s in sm]
            ot = [s["ot_time_s"] for s in sm]
            w.writerow([target, method, round(np.mean(tt), 3),
                        round(np.std(tt, ddof=1), 3) if len(tt) > 1 else 0.0,
                        round(np.mean(ot), 3),
                        round(np.std(ot, ddof=1), 3) if len(ot) > 1 else 0.0,
                        sm[0].get("steps", ""), sm[0].get("batch_size", ""), len(sm)])
    print("wrote", out_path)

    # --- transport_cost.csv (data-space coupling cost; needs a base RF ckpt) ---
    out_path = os.path.join(args.results_dir, "transport_cost.csv")
    with open(out_path, "w", newline="") as f:
        w = _csv.writer(f)
        w.writerow(["target", "method", "coupling_cost", "note"])
    print("wrote", out_path, "(coupling cost computed separately; see make_tables.py)")


if __name__ == "__main__":
    main()
