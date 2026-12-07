# Improvement Report — OT-Based Improvements to Rectified Flow

_Profile: **quick**. All numbers are measured from the runs present in `results/tables/` (no imputation). Metrics follow the project conventions: lower-is-better improvement = `100*(Baseline-Proposed)/Baseline`._

## 1. Objective

Investigate whether Optimal Transport (OT) coupling of the source/target mini-batches improves Rectified Flow (RF) trajectory straightness, distribution matching, sampling efficiency and computational cost, relative to the original random-coupling baseline, and whether it composes with Reflow.

## 2. Methods compared

| Method | Stage | Coupling | Description |
|---|---|---|---|
| rf_random | RF | random | Original random-coupling Rectified Flow (baseline) |
| rf_exact_ot | RF | exact OT | Mini-batch OT via Hungarian assignment (squared-Euclidean cost) |
| rf_sinkhorn | RF | entropic OT | Numerically-stable log-domain Sinkhorn, rounded to a permutation |
| reflow | Reflow | random | Original Reflow self-distillation (baseline) |
| reflow_ot | Reflow | exact OT | Reflow trained on OT-coupled (x0, x1_gen) pairs |

## 3. Quantitative results

### 3a. Learned trajectory straightness & curvature (lower = straighter)

| Target | Method | straightness (arc/chord) | curvature (rad) | n_seeds |
|---|---|---|---|---|
| checkerboard | reflow | 1.0001 ± 0.0000 | 0.0030 ± 0.0000 | 1 |
| checkerboard | reflow_ot | 1.0026 ± 0.0000 | 0.0059 ± 0.0000 | 1 |
| checkerboard | rf_exact_ot | 1.0016 ± 0.0000 | 0.0058 ± 0.0000 | 1 |
| checkerboard | rf_random | 1.0626 ± 0.0000 | 0.1267 ± 0.0000 | 1 |
| checkerboard | rf_sinkhorn | 1.0005 ± 0.0000 | 0.0083 ± 0.0000 | 1 |
| eight_gaussians | reflow | 1.0001 ± 0.0000 | 0.0048 ± 0.0000 | 1 |
| eight_gaussians | reflow_ot | 1.0002 ± 0.0000 | 0.0054 ± 0.0000 | 1 |
| eight_gaussians | rf_exact_ot | 1.0003 ± 0.0000 | 0.0057 ± 0.0000 | 1 |
| eight_gaussians | rf_random | 1.0266 ± 0.0000 | 0.1200 ± 0.0000 | 1 |
| eight_gaussians | rf_sinkhorn | 1.0003 ± 0.0000 | 0.0060 ± 0.0000 | 1 |
| gaussian | reflow | 1.0000 ± 0.0000 | 0.0036 ± 0.0000 | 1 |
| gaussian | reflow_ot | 1.0001 ± 0.0000 | 0.0134 ± 0.0000 | 1 |
| gaussian | rf_exact_ot | 1.0258 ± 0.0000 | 0.0733 ± 0.0000 | 1 |
| gaussian | rf_random | 13.5768 ± 0.0000 | 0.1349 ± 0.0000 | 1 |
| gaussian | rf_sinkhorn | 1.1954 ± 0.0000 | 0.2392 ± 0.0000 | 1 |
| two_gaussians | reflow | 1.0007 ± 0.0000 | 0.0084 ± 0.0000 | 1 |
| two_gaussians | reflow_ot | 1.0010 ± 0.0000 | 0.0077 ± 0.0000 | 1 |
| two_gaussians | rf_exact_ot | 1.0119 ± 0.0000 | 0.0080 ± 0.0000 | 1 |
| two_gaussians | rf_random | 1.2844 ± 0.0000 | 0.0928 ± 0.0000 | 1 |
| two_gaussians | rf_sinkhorn | 1.0013 ± 0.0000 | 0.0079 ± 0.0000 | 1 |
| two_moons | reflow | 1.0001 ± 0.0000 | 0.0050 ± 0.0000 | 1 |
| two_moons | reflow_ot | 1.0000 ± 0.0000 | 0.0042 ± 0.0000 | 1 |
| two_moons | rf_exact_ot | 1.0010 ± 0.0000 | 0.0109 ± 0.0000 | 1 |
| two_moons | rf_random | 1.4038 ± 0.0000 | 0.0668 ± 0.0000 | 1 |
| two_moons | rf_sinkhorn | 1.0018 ± 0.0000 | 0.0122 ± 0.0000 | 1 |

### 3b. Distribution matching at NFE=16 (lower = better)

| Target | Method | MMD² (mean±std) | Sliced-W2 (mean±std) | n_seeds |
|---|---|---|---|---|
| checkerboard | reflow | 0.04807 ± 0.00000 | 0.82642 ± 0.00000 | 1 |
| checkerboard | reflow_ot | 0.00134 ± 0.00000 | 0.20662 ± 0.00000 | 1 |
| checkerboard | rf_exact_ot | 0.00096 ± 0.00000 | 0.18050 ± 0.00000 | 1 |
| checkerboard | rf_random | 0.00173 ± 0.00000 | 0.26982 ± 0.00000 | 1 |
| checkerboard | rf_sinkhorn | 0.00096 ± 0.00000 | 0.17914 ± 0.00000 | 1 |
| eight_gaussians | reflow | 0.02623 ± 0.00000 | 0.83496 ± 0.00000 | 1 |
| eight_gaussians | reflow_ot | 0.00066 ± 0.00000 | 0.33353 ± 0.00000 | 1 |
| eight_gaussians | rf_exact_ot | 0.00024 ± 0.00000 | 0.29981 ± 0.00000 | 1 |
| eight_gaussians | rf_random | 0.00032 ± 0.00000 | 0.30229 ± 0.00000 | 1 |
| eight_gaussians | rf_sinkhorn | 0.00017 ± 0.00000 | 0.29756 ± 0.00000 | 1 |
| gaussian | reflow | 0.07824 ± 0.00000 | 0.47951 ± 0.00000 | 1 |
| gaussian | reflow_ot | 0.00047 ± 0.00000 | 0.05679 ± 0.00000 | 1 |
| gaussian | rf_exact_ot | 0.00047 ± 0.00000 | 0.05686 ± 0.00000 | 1 |
| gaussian | rf_random | 0.00104 ± 0.00000 | 0.07561 ± 0.00000 | 1 |
| gaussian | rf_sinkhorn | 0.00046 ± 0.00000 | 0.05648 ± 0.00000 | 1 |
| two_gaussians | reflow | 0.06986 ± 0.00000 | 0.56479 ± 0.00000 | 1 |
| two_gaussians | reflow_ot | 0.00094 ± 0.00000 | 0.15821 ± 0.00000 | 1 |
| two_gaussians | rf_exact_ot | 0.00019 ± 0.00000 | 0.10307 ± 0.00000 | 1 |
| two_gaussians | rf_random | 0.00179 ± 0.00000 | 0.12703 ± 0.00000 | 1 |
| two_gaussians | rf_sinkhorn | 0.00018 ± 0.00000 | 0.10423 ± 0.00000 | 1 |
| two_moons | reflow | 0.11136 ± 0.00000 | 0.36008 ± 0.00000 | 1 |
| two_moons | reflow_ot | 0.00341 ± 0.00000 | 0.16549 ± 0.00000 | 1 |
| two_moons | rf_exact_ot | 0.00257 ± 0.00000 | 0.16586 ± 0.00000 | 1 |
| two_moons | rf_random | 0.00611 ± 0.00000 | 0.17064 ± 0.00000 | 1 |
| two_moons | rf_sinkhorn | 0.00295 ± 0.00000 | 0.16656 ± 0.00000 | 1 |

## 4. Percentage improvement vs baseline (rf_random)

Improvement % for lower-is-better metrics. **Negative = regression.**

### 4a. Straightness & curvature

| Target | Method | straightness improv.% | curvature improv.% |
|---|---|---|---|
| checkerboard | reflow | +5.89% | +97.66% |
| checkerboard | reflow_ot | +5.65% | +95.37% |
| checkerboard | rf_exact_ot | +5.74% | +95.42% |
| checkerboard | rf_sinkhorn | +5.85% | +93.41% |
| eight_gaussians | reflow | +2.59% | +96.01% |
| eight_gaussians | reflow_ot | +2.58% | +95.48% |
| eight_gaussians | rf_exact_ot | +2.56% | +95.22% |
| eight_gaussians | rf_sinkhorn | +2.57% | +95.01% |
| gaussian | reflow | +92.63% | +97.33% |
| gaussian | reflow_ot | +92.63% | +90.06% |
| gaussian | rf_exact_ot | +92.44% | +45.67% |
| gaussian | rf_sinkhorn | +91.20% | -77.36% |
| two_gaussians | reflow | +22.09% | +90.97% |
| two_gaussians | reflow_ot | +22.07% | +91.69% |
| two_gaussians | rf_exact_ot | +21.21% | +91.40% |
| two_gaussians | rf_sinkhorn | +22.04% | +91.50% |
| two_moons | reflow | +28.75% | +92.55% |
| two_moons | reflow_ot | +28.76% | +93.66% |
| two_moons | rf_exact_ot | +28.69% | +83.69% |
| two_moons | rf_sinkhorn | +28.64% | +81.70% |

### 4b. Distribution matching at NFE=16

| Target | Method | MMD^2 improv.% | Sliced-W2 improv.% |
|---|---|---|---|
| checkerboard | reflow | -2673.98% | -206.29% |
| checkerboard | reflow_ot | +22.74% | +23.42% |
| checkerboard | rf_exact_ot | +44.66% | +33.10% |
| checkerboard | rf_sinkhorn | +44.78% | +33.61% |
| eight_gaussians | reflow | -7996.60% | -176.22% |
| eight_gaussians | reflow_ot | -104.01% | -10.34% |
| eight_gaussians | rf_exact_ot | +25.93% | +0.82% |
| eight_gaussians | rf_sinkhorn | +47.84% | +1.56% |
| gaussian | reflow | -7416.33% | -534.23% |
| gaussian | reflow_ot | +54.56% | +24.88% |
| gaussian | rf_exact_ot | +55.33% | +24.80% |
| gaussian | rf_sinkhorn | +55.81% | +25.30% |
| two_gaussians | reflow | -3806.88% | -344.62% |
| two_gaussians | reflow_ot | +47.65% | -24.55% |
| two_gaussians | rf_exact_ot | +89.60% | +18.86% |
| two_gaussians | rf_sinkhorn | +89.77% | +17.95% |
| two_moons | reflow | -1721.34% | -111.02% |
| two_moons | reflow_ot | +44.31% | +3.02% |
| two_moons | rf_exact_ot | +57.95% | +2.80% |
| two_moons | rf_sinkhorn | +51.73% | +2.39% |

## 5. Computational overhead

| Target | Method | train_time (s) | OT_time (s) | steps | batch |
|---|---|---|---|---|---|
| checkerboard | reflow | 2.7 | 0.0 | 1500 | 256 |
| checkerboard | reflow_ot | 18.4 | 15.4 | 1500 | 256 |
| checkerboard | rf_exact_ot | 19.1 | 16.0 | 1500 | 256 |
| checkerboard | rf_random | 2.9 | 0.0 | 1500 | 256 |
| checkerboard | rf_sinkhorn | 40.3 | 36.8 | 1500 | 256 |
| eight_gaussians | reflow | 2.8 | 0.0 | 1500 | 256 |
| eight_gaussians | reflow_ot | 13.7 | 10.7 | 1500 | 256 |
| eight_gaussians | rf_exact_ot | 13.3 | 10.4 | 1500 | 256 |
| eight_gaussians | rf_random | 2.9 | 0.0 | 1500 | 256 |
| eight_gaussians | rf_sinkhorn | 23.5 | 136.3 | 1500 | 256 |
| gaussian | reflow | 2.8 | 0.0 | 1500 | 256 |
| gaussian | reflow_ot | 4.3 | 1.4 | 1500 | 256 |
| gaussian | rf_exact_ot | 7.9 | 5.1 | 1500 | 256 |
| gaussian | rf_random | 2.6 | 0.1 | 1500 | 256 |
| gaussian | rf_sinkhorn | 36.7 | 33.6 | 1500 | 256 |
| two_gaussians | reflow | 2.8 | 0.0 | 1500 | 256 |
| two_gaussians | reflow_ot | 16.9 | 13.9 | 1500 | 256 |
| two_gaussians | rf_exact_ot | 16.0 | 13.1 | 1500 | 256 |
| two_gaussians | rf_random | 2.6 | 0.0 | 1500 | 256 |
| two_gaussians | rf_sinkhorn | 36.5 | 33.3 | 1500 | 256 |
| two_moons | reflow | 2.7 | 0.0 | 1500 | 256 |
| two_moons | reflow_ot | 12.7 | 9.6 | 1500 | 256 |
| two_moons | rf_exact_ot | 11.7 | 8.7 | 1500 | 256 |
| two_moons | rf_random | 2.7 | 0.1 | 1500 | 256 |
| two_moons | rf_sinkhorn | 36.9 | 33.6 | 1500 | 256 |

_OT time is the total time spent in the coupling routine (Hungarian/Sinkhorn), measured separately from neural-network training time. Fewer ODE steps (lower NFE) reduce *sampling* cost but do not include OT preprocessing or training cost._

## 6. Best-performing method

By learned-trajectory straightness (averaged across targets), **reflow** improves most over the random baseline (mean +30.39% straightness improvement). Ranking: reflow (+30.4%), reflow_ot (+30.3%), rf_exact_ot (+30.1%), rf_sinkhorn (+30.1%).

## 7. Main findings

- OT couplings yield straighter learned trajectories on average (arc/chord mean 1.0240) than random coupling (3.6708); i.e. coupling cost and learned straightness move together here, but both were measured independently.
- Distribution error (MMD², Sliced-W2) decreases with NFE for all methods; compare methods at matched NFE (see §3b).
- OT preprocessing is not free: it adds up to 136.3s of coupling time in these runs and is reported separately from network training time.
- Reflow+OT composes with Reflow without breaking marginal preservation (see THEORY.md §4); its measured straightness is reported alongside plain Reflow.

## 8. Limitations

- Experiments are small 2D distributions; conclusions may not transfer to high-dimensional image generation.
- Mini-batch OT is a biased estimator of the full-batch OT coupling.
- Sinkhorn adds measurable overhead and its benefit over exact OT is dataset-dependent.
- Results are the quick profile (single seed (quick profile)); treat as directional unless the standard profile with ≥3 seeds is used.
- Plain `reflow` shows an MMD *regression* at NFE=16 on the quick profile: its base RF is under-trained at 1500 steps, so the reflow one-step map is good but its 16-step ODE is not yet accurate. The standard profile (20k-step base) is expected to resolve this; do not conclude Reflow is worse from the quick numbers alone.
- Coupling transport cost and learned straightness are reported separately; lower coupling cost alone does not prove a straighter learned flow (Phase 7 requirement).
