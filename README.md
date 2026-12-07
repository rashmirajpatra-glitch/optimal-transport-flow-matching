# OT-RF: Optimal Transport Couplings for Rectified Flow

A research implementation that studies whether **Optimal Transport (OT)** coupling of
source/target mini-batches improves **Rectified Flow** (Liu, Gong, Liu; ICLR 2023,
[arXiv:2209.03003](https://arxiv.org/abs/2209.03003)) on trajectory straightness,
distribution matching, sampling efficiency, and computational cost — and whether OT
composes with **Reflow**.

## Methods

| Method | Stage | Coupling |
|---|---|---|
| `rf_random` | RF | random (paper baseline) |
| `rf_exact_ot` | RF | exact OT (Hungarian assignment) |
| `rf_sinkhorn` | RF | entropic OT (log-domain Sinkhorn) |
| `reflow` | Reflow | random (paper baseline) |
| `reflow_ot` | Reflow | exact OT |

The architecture and objective are fixed; only the mini-batch pairing changes, so
couplings can be swapped in without touching anything else. A batch-size-aware amortized
OT option (`ot_every`, `ot_max_batch`) reduces OT overhead on larger batches.

## Project layout

```
ot_rf/        Python package (data, coupling, models, sampling, metrics, train, eval, viz, profiles, hardware)
scripts/      run_experiment, run_all, aggregate_results, make_tables, make_figures, make_report
tests/        pytest unit tests
checkpoints/  trained model checkpoints (per target/method/seed)
results/      metrics CSVs, summary JSONs, and figures
logs/         run logs
```

## Installation

Requires Python 3.10+ (developed against 3.14) with PyTorch. CPU works; a CUDA GPU is
faster.

```bash
python -m pip install -r requirements.txt
```

Dependencies: `torch`, `numpy`, `scipy`, `matplotlib`, `pytest`.

## Running

Work from the repository root (the package imports as `ot_rf`).

```bash
# unit tests
python -m pytest -q

# hardware report
python -m ot_rf.hardware

# one experiment
python scripts/run_experiment.py --target eight_gaussians --method rf_exact_ot \
    --profile quick --seed 0

# full campaign (dependency-ordered, sequential, auto-resume)
python scripts/run_all.py --profile quick        # minutes on CPU
python scripts/run_all.py --profile standard     # the main experiments (GPU recommended)

# post-processing
python scripts/aggregate_results.py --profile quick
python scripts/make_tables.py
python scripts/make_figures.py
python scripts/make_report.py --profile quick
```

Data are procedural, seeded 2-D distributions (Gaussian, two Gaussians, eight Gaussians,
two moons, checkerboard) generated on the fly — there is no dataset download.

Three profiles are defined in `ot_rf/profiles.py`: `quick` (validation, 1 seed),
`standard` (3 seeds, the main experiments), and `extended` (5 seeds).

## Notes

- Mini-batch OT is a biased estimator of full-batch OT.
- The single-seed `quick` results are directional; use the `standard` profile (≥3 seeds)
  for evidence-grade comparisons.
- `ot_rf/viz.py` figures are written to `results/figures/`; the mathematical formulation
  (including Reflow+OT consistency) is documented in [`THEORY.md`](THEORY.md).
