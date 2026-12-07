"""Coupling schemes between source X0 and target X1 mini-batches.

All functions return an index permutation ``pi`` such that the coupled pair for the
i-th sample is ``(X0[i], X1[pi[i]])``. This keeps the training objective (the
1-rectified-flow interpolation) *unchanged*; only the pairing changes.

Cost matrix: C[i, j] = ||X0[i] - X1[j]||^2  (squared Euclidean).
We solve   min_pi sum_i C[i, pi(i)]  (linear sum assignment).

Marginals are preserved exactly: random shuffling and OT assignment are both
permutations of X1, so every X0[i] and every X1[j] is used exactly once.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment


def _cost_matrix(x0: torch.Tensor, x1: torch.Tensor) -> torch.Tensor:
    """C[i, j] = ||x0[i] - x1[j]||^2."""
    # (n,1,d) - (1,n,d) -> squared sum over d
    diff = x0.unsqueeze(1) - x1.unsqueeze(0)
    return (diff ** 2).sum(dim=-1)


def random_coupling(x0: torch.Tensor, x1: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
    """Independent coupling: pair X0[i] with X1 shuffled uniformly (baseline)."""
    n = x0.shape[0]
    perm = torch.randperm(n, generator=generator)
    return perm


def exact_ot_coupling(x0: torch.Tensor, x1: torch.Tensor) -> torch.Tensor:
    """Exact mini-batch OT via Hungarian algorithm (linear_sum_assignment).

    Returns ``pi`` with pi[i] = target index assigned to source i, minimising the
    total squared-Euclidean transport cost within the mini-batch.
    """
    with torch.no_grad():
        C = _cost_matrix(x0, x1).detach().cpu().numpy().astype(np.float64)
    row_ind, col_ind = linear_sum_assignment(C)
    # row_ind is [0..n-1]; col_ind[i] is the target index matched to source i.
    assert np.array_equal(row_ind, np.arange(C.shape[0]))
    return torch.as_tensor(col_ind, dtype=torch.long, device=x0.device)


def sinkhorn_coupling(x0: torch.Tensor, x1: torch.Tensor, eps: float = 0.05,
                      n_iters: int = 100, tol: float = 1e-3) -> torch.Tensor:
    """Entropic OT via numerically stable Sinkhorn (log-domain), then rounding.

    Solves   min_P <P, C> + eps * KL(P || mu nu^T)  s.t. P 1 = mu, P^T 1 = nu
    with uniform marginals. To recover a *permutation* (so marginals are exactly
    preserved and the RF interpolation stays well-defined per-sample), we round the
    transport plan to a hard assignment via linear_sum_assignment on the negative
    plan (maximise matched mass).

    eps: entropic regularisation strength. n_iters: max Sinkhorn iterations.
    tol: early-stop when the marginal scaling error drops below tol.

    Implementation is vectorised in torch (CPU) for speed; runs entirely on CPU
    which is faster than GPU round-trips for the small n typical here.
    """
    with torch.no_grad():
        C = _cost_matrix(x0, x1).detach().cpu().double()
    n = C.shape[0]
    logK = -C / eps  # (n, n) log Gibbs kernel
    log_mu = torch.full((n,), -math.log(n), dtype=torch.float64)
    u = torch.zeros(n, dtype=torch.float64)
    v = torch.zeros(n, dtype=torch.float64)
    iters_used = 0
    for i in range(n_iters):
        # row scaling: u = log_mu - logsumexp(logK + v, dim=1)
        u = log_mu - torch.logsumexp(logK + v[None, :], dim=1)
        # col scaling: v = log_mu - logsumexp(logK + u, dim=0)
        v = log_mu - torch.logsumexp(logK + u[:, None], dim=0)
        iters_used = i + 1
        # early stop: check uniformity of row marginals of the current plan
        if (i + 1) % 10 == 0:
            log_P = u[:, None] + logK + v[None, :]
            row = torch.logsumexp(log_P, dim=1)
            err = float((row - log_mu).abs().max())
            if err < tol:
                break
    log_P = u[:, None] + logK + v[None, :]
    P = torch.exp(log_P)
    # Round the soft plan to a hard permutation by maximising matched mass.
    row_ind, col_ind = linear_sum_assignment((-P).numpy())
    assert np.array_equal(row_ind, np.arange(n))
    return torch.as_tensor(col_ind, dtype=torch.long, device=x0.device)


def couple(x0: torch.Tensor, x1: torch.Tensor, method: str,
           generator: torch.Generator | None = None, **kwargs) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the coupled (x0, x1_paired) batch for a given coupling method.

    method in {'random', 'exact_ot', 'sinkhorn'}.
    """
    if method == "random":
        pi = random_coupling(x0, x1, generator)
    elif method == "exact_ot":
        pi = exact_ot_coupling(x0, x1)
    elif method == "sinkhorn":
        eps = kwargs.get("eps", 0.05)
        n_iters = kwargs.get("n_iters", 100)
        pi = sinkhorn_coupling(x0, x1, eps=eps, n_iters=n_iters)
    else:
        raise ValueError(f"Unknown coupling '{method}'.")
    return x0, x1[pi]
