# THEORY.md — Mathematical formulation

## 1. Rectified Flow (paper, Liu–Gong–Liu ICLR 2023)

Given two distributions with samples `X0 ~ p0` (source, standard Gaussian) and
`X1 ~ p1` (target), a **coupling** `π(X0, X1)` joins them. Rectified Flow (RF) fits a
velocity field `v_θ(x, t)` to the linear interpolation

    x_t = (1 - t) X0 + t X1,       dx_t/dt = X1 - X0,        t ∈ [0, 1],

by minimising the conditional MSE objective (paper Eq. for 1-RF):

    L(θ) = E_{t, (X0,X1) ~ π} || v_θ(x_t, t) - (X1 - X0) ||².

Generating = solving the ODE `dx/dt = v_θ(x, t)` from `t=0` (a Gaussian sample) to
`t=1`. With Euler stepping using `k` steps the cost is `k` function evaluations (NFE).

**Crucial:** the *architecture* and the *objective form* are fixed; the only thing a
coupling changes is **which target sample `X1` is paired with each source sample
`X0`** in the mini-batch. The marginal of `X1` used is unchanged (every coupling is a
permutation, so source and target marginals are exactly preserved). This is exactly
why OT couplings can be swapped in without touching anything else.

## 2. Couplings

For a mini-batch `{X0[i]}_{i=1..n}, {X1[j]}_{j=1..n}`, define the cost matrix

    C[i, j] = || X0[i] - X1[j] ||²   (squared Euclidean).

- **Random (independent) coupling (A).** `X1` is shuffled uniformly: `X1[π(i)]` with
  `π` a random permutation. This is the paper's default; it is *not* a low-cost coupling.
- **Exact mini-batch OT (B).** Solve the assignment problem
      min_π Σ_i C[i, π(i)],
  via the Hungarian algorithm (`scipy.optimize.linear_sum_assignment`). Exact optimal
  transport cost for the empirical mini-batch. Complexity O(n³); on CPU for n ≤ 512
  this is fast (measured ~7 ms per 256×256 solve).
- **Entropic OT / Sinkhorn (C).** Solve
      min_{P ≥ 0} ⟨P, C⟩ + ε·KL(P ‖ μ νᵀ)   s.t.  P·1 = μ, Pᵀ·1 = ν,  μ = ν = 1/n,
  in the numerically stable log-domain (row/col log-scaling with potentials u, v):
      u = log μ - logsumexp(log K + v, axis=1),
      v = log μ - logsumexp(log K + u, axis=0),     log K = -C/ε.
  The soft plan `P = exp(u + logK + v)` is then **rounded to a hard permutation** by
  maximising matched mass (`linear_sum_assignment(-P)`), so marginals stay exactly
  preserved and the per-sample interpolation stays well defined. Entropic OT is
  O(n²) per iteration and is a smoother, cheaper-to-compute approximation to exact OT.

Both OT couplings **reduce** the pairing transport cost relative to random coupling
(verified by unit test `test_exact_ot_reduces_cost_vs_random` /
`test_sinkhorn_reduces_cost_vs_random`), but a lower *coupling* cost does **not**
by itself mean the *learned* flow is straighter — we measure straightness/curvature
of the learned trajectories independently (Phase 7).

## 3. Reflow (paper Algorithm 1)

Reflow distils a trained RF onto **its own generated pairs**. Given a trained `v`,
sample `X0 ~ p0` and integrate the ODE to obtain `X1_gen = Ψ(X0)` (the model's
one-/few-step map). Then re-train a fresh model on the pairs `(X0, X1_gen)` with the
same objective. Because `X1_gen` is (approximately) deterministic in `X0`, the new
interpolation trajectories are far straighter, and one-/few-step generation improves.

## 4. Is Reflow + OT (E) mathematically consistent? — Yes.

The concern: does applying OT to Reflow break the Reflow procedure? It does not,
because Reflow **still requires a coupling** between the source samples `X0` and the
generated targets `X1_gen`. Reflow's marginal-preservation argument needs:

1. `X0 ~ p0` and `X1_gen` have the right marginals (true: `X1_gen = Ψ(X0)` and OT
   permutation does not change either marginal), and
2. the training pairs are a valid coupling of `p0` and `p1_gen = Ψ#p0` (true: a
   permutation of `X1_gen` is still a coupling of the same two empirical sets).

Replacing the default pairing `(X0[i], X1_gen[i])` (which in plain Reflow is the
"identity" coupling inherited from how the pairs were generated) with the OT pairing
`(X0[i], X1_gen[π*(i)])` simply selects a **different, lower-transport-cost coupling
of the same two empirical marginals**. All of Reflow's guarantees (straighter
trajectories, valid flow from p0 to p1) still hold because:

- the objective form is unchanged;
- `x_t = (1-t) X0 + t X1_gen[π*(i)]` is still a valid interpolation whose velocity
  target `X1_gen[π*(i)] - X0` is a martingale-difference-free pair coupling p0 → p1_gen;
- marginals of both endpoint sets are exactly preserved (permutation).

The intuition is that Reflow already removes much of the crossing in the *learned*
trajectories, and OT additionally removes crossing in the *pairing* used for
distillation; the two act on different objects and compose without contradiction.
(Empirically we verify this rather than rely on the argument — see results tables.)

## 5. Metrics definitions (Phase 7)

- **Mean squared transport cost** (coupling, data space): `mean_i ||X0[i] - X1[π(i)]||²`.
  Lower = cheaper coupling. Reported separately from learned straightness.
- **Trajectory straightness** (learned flow): integrate the learned ODE with fine
  steps; `arc_length / chord_length`, averaged over samples. `1.0` = perfectly
  straight; `> 1` = curved. Lower is straighter. NFE-independent (property of `v`).
- **Trajectory curvature** (learned flow): mean discrete turning angle (radians)
  between consecutive segment directions. Lower = straighter.
- **Distribution matching**: Gaussian-kernel MMD² and Sliced Wasserstein-2 between
  generated samples and true target samples. Lower = better.
- **Sampling time / training time / OT time / NFE / peak memory**: measured directly
  (see `ot_rf/metrics.py`). OT time is accumulated separately from NN time.

## 6. Improvement percentages (report)

Lower-is-better metric: `Improvement% = 100 × (Baseline - Proposed) / Baseline`.
Higher-is-better: `Improvement% = 100 × (Proposed - Baseline) / Baseline`.
Negative values are regressions. Only measured values are reported.
