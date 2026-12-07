#!/usr/bin/env python
"""Run all experiments sequentially (targets x methods x seeds).

Usage (from ot_rf/):
    py scripts/run_all.py --profile quick
    py scripts/run_all.py --profile standard --targets eight_gaussians,checkerboard

Resumes automatically. Never launches experiments concurrently (see Phase 13).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ot_rf.data import TARGETS
from ot_rf.profiles import METHODS

# Default target subset for the primary experiments.
DEFAULT_TARGETS = [
    "gaussian", "two_gaussians", "eight_gaussians", "two_moons", "checkerboard",
]
# Methods to run per target. reflow methods depend on their base RF, so we order them.
METHOD_ORDER = [
    "rf_random", "rf_exact_ot", "rf_sinkhorn", "reflow", "reflow_ot",
]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--profile", default="quick", choices=["quick", "standard", "extended"])
    p.add_argument("--targets", default=None,
                   help="Comma-separated targets. Default: all 5.")
    p.add_argument("--methods", default=None,
                   help="Comma-separated methods. Default: all.")
    p.add_argument("--seeds", type=int, nargs="+", default=None,
                   help="Override seeds.")
    p.add_argument("--dry_run", action="store_true", help="Print commands only.")
    return p.parse_args()


def main():
    args = parse_args()
    targets = args.targets.split(",") if args.targets else DEFAULT_TARGETS
    methods = args.methods.split(",") if args.methods else METHOD_ORDER
    for t in targets:
        if t not in TARGETS:
            raise SystemExit(f"Unknown target {t}.")
    for m in methods:
        if m not in METHODS:
            raise SystemExit(f"Unknown method {m}.")

    from ot_rf.profiles import get_profile
    seeds = args.seeds or get_profile(args.profile)["seeds"]

    # Build a dependency-ordered list: run base RF before reflow.
    def needs_base(m):
        return METHODS[m].get("base")

    todo = []
    for t in targets:
        for m in methods:
            for s in seeds:
                todo.append((t, m, s))

    # Reorder so each base runs before its reflow for the same (target, seed).
    todo.sort(key=lambda x: METHOD_ORDER.index(x[1]))

    script = os.path.join("scripts", "run_experiment.py")
    failures = []
    for (t, m, s) in todo:
        cmd = [sys.executable, script, "--target", t, "--method", m,
               "--profile", args.profile, "--seed", str(s)]
        print("[cmd]", " ".join(cmd), flush=True)
        if args.dry_run:
            continue
        r = subprocess.run(cmd)
        if r.returncode != 0:
            failures.append((t, m, s))
            print(f"[FAIL] {t}/{m}/seed{s} rc={r.returncode}", flush=True)
    if failures:
        print("FAILURES:", failures)
        sys.exit(1)
    print("[run_all] all experiments complete")


if __name__ == "__main__":
    main()
