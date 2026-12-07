"""Experiment profiles: quick, standard, extended.

Profiles set conservative defaults for CPU/modest-GPU. All values are overridable
via CLI flags. Jarvis AI Labs should use 'standard'.
"""

from __future__ import annotations

PROFILES = {
    # QUICK: verify the pipeline end-to-end in minutes on CPU.
    "quick": {
        "batch_size": 256,
        "steps": 1500,
        "hidden_dim": 64,
        "lr": 1e-3,
        "eval_samples": 2000,
        "nfe_list": [1, 2, 4, 8, 16],
        "seeds": [0],
        "reflow_steps": 1500,
        "reflow_n_steps": 2,
    },
    # STANDARD: the actual coursework experiments (Jarvis).
    "standard": {
        "batch_size": 512,
        "steps": 20000,
        "hidden_dim": 128,
        "lr": 1e-3,
        "eval_samples": 5000,
        "nfe_list": [1, 2, 4, 8, 16],
        "seeds": [0, 1, 2],
        "reflow_steps": 20000,
        "reflow_n_steps": 2,
    },
    # EXTENDED: extra compute for smoother curves / more seeds.
    "extended": {
        "batch_size": 512,
        "steps": 50000,
        "hidden_dim": 256,
        "lr": 1e-3,
        "eval_samples": 10000,
        "nfe_list": [1, 2, 4, 8, 16],
        "seeds": [0, 1, 2, 3, 4],
        "reflow_steps": 50000,
        "reflow_n_steps": 2,
    },
}

# Methods compared (A-F). reflow_* methods require a base RF run first.
METHODS = {
    "rf_random": {"stage": "rf", "coupling": "random"},
    "rf_exact_ot": {"stage": "rf", "coupling": "exact_ot"},
    "rf_sinkhorn": {"stage": "rf", "coupling": "sinkhorn"},
    "reflow": {"stage": "reflow", "coupling": "random", "base": "rf_random"},
    "reflow_ot": {"stage": "reflow", "coupling": "exact_ot", "base": "rf_exact_ot"},
}


def get_profile(name: str) -> dict:
    if name not in PROFILES:
        raise ValueError(f"Unknown profile '{name}'. Choose from {list(PROFILES)}.")
    return dict(PROFILES[name])
