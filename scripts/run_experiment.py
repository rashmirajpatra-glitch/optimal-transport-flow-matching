#!/usr/bin/env python
"""Run a single (target, method, seed) experiment end-to-end.

Usage (from ot_rf/):
    py scripts/run_experiment.py --target eight_gaussians --method rf_exact_ot \
        --profile quick --seed 0

Resumes automatically from checkpoints/<target>/<method>/seed<seed>/ if present.
Writes a per-run metrics CSV to results/tables/ and logs to logs/.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ot_rf.eval import evaluate_model, transport_cost_table
from ot_rf.hardware import conservative_batch_size, detect_hardware, select_device
from ot_rf.models import make_model
from ot_rf.profiles import METHODS, get_profile
from ot_rf.train import TrainConfig, RFTrainer, generate_reflow_pairs, train_reflow


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--target", required=True)
    p.add_argument("--method", required=True, choices=list(METHODS))
    p.add_argument("--profile", default="quick", choices=["quick", "standard", "extended"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default=None)
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--hidden_dim", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--eval_samples", type=int, default=None)
    p.add_argument("--nfe", type=int, nargs="+", default=None)
    p.add_argument("--results_dir", default="results/tables")
    p.add_argument("--ckpt_root", default="checkpoints")
    p.add_argument("--log_dir", default="logs")
    return p.parse_args()


def main():
    args = parse_args()
    prof = get_profile(args.profile)
    ms = METHODS[args.method]

    device = args.device or select_device()
    info = detect_hardware()
    print(f"[hw] device={device} cuda={info['cuda_available']} "
          f"cores={info['cpu_count']} ram={info['cpu_ram_gb']}GB")

    run_name = f"{args.target}/{args.method}/seed{args.seed}"
    ckpt_dir = os.path.join(args.ckpt_root, run_name)
    os.makedirs(args.results_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)

    bs = args.batch_size or conservative_batch_size(device, prof["batch_size"], prof["batch_size"])
    cfg = TrainConfig(
        target=args.target,
        coupling=ms["coupling"],
        arch="mlp",
        hidden_dim=args.hidden_dim or prof["hidden_dim"],
        dim=2,
        batch_size=bs,
        steps=args.steps or prof["steps"],
        lr=args.lr or prof["lr"],
        seed=args.seed,
        device=device,
        ckpt_dir=ckpt_dir,
        ckpt_every=max(100, prof["steps"] // 10),
        log_every=max(50, prof["steps"] // 20),
        profile=args.profile,
    )

    print(f"[run] {run_name} profile={args.profile} bs={bs} steps={cfg.steps}")
    if args.method.startswith("reflow"):
        base_run = os.path.join(args.ckpt_root, args.target, ms["base"], f"seed{args.seed}")
        if not os.path.exists(os.path.join(base_run, "ckpt_final.pt")):
            raise SystemExit(
                f"Base RF checkpoint missing: {base_run}. Run --method {ms['base']} first.")
        trainer = train_reflow(cfg, base_run, n_steps=prof["reflow_n_steps"], resume=True)
    else:
        trainer = RFTrainer(cfg).train(resume=True)

    # Evaluate
    nfe_list = args.nfe or prof["nfe_list"]
    eval_samples = args.eval_samples or prof["eval_samples"]
    rows = evaluate_model(trainer.model, cfg, nfe_list, eval_samples, args.seed)

    out_csv = os.path.join(args.results_dir, f"{args.target}_{args.method}_seed{args.seed}.csv")
    keys = list(rows[0].keys())
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})
    print(f"[done] wrote {out_csv}")

    # Timing summary
    summary = {
        "target": args.target, "method": args.method, "seed": args.seed,
        "profile": args.profile, "steps": cfg.steps, "batch_size": bs,
        "train_time_s": round(trainer.train_time, 3),
        "ot_time_s": round(trainer.ot_time, 3),
        "final_loss": round(trainer.best_loss, 6),
        "device": device,
    }
    print("[summary]", json.dumps(summary))
    with open(os.path.join(args.results_dir, f"{args.target}_{args.method}_seed{args.seed}_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
