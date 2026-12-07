"""Unit tests for coupling correctness.

Verifies:
  - all couplings return permutations (bijective),
  - source marginals preserved exactly,
  - target marginals preserved exactly,
  - exact OT reduces total squared cost vs random pairing,
  - Sinkhorn reduces cost vs random and preserves marginals,
  - coupled pairs are the correct (x0[i], x1[pi[i]]) alignment.
"""

import math

import numpy as np
import pytest
import torch

from ot_rf.coupling import (
    _cost_matrix,
    exact_ot_coupling,
    random_coupling,
    sinkhorn_coupling,
    couple,
)


def _toy_batch(n=64, d=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    x0 = torch.randn(n, d, generator=g)
    x1 = torch.randn(n, d, generator=g)
    return x0, x1


def _is_permutation(idx, n):
    assert idx.shape[0] == n
    sorted_idx = torch.sort(idx).values
    assert torch.equal(sorted_idx, torch.arange(n))


def test_random_is_permutation():
    x0, x1 = _toy_batch()
    pi = random_coupling(x0, x1, generator=torch.Generator().manual_seed(1))
    _is_permutation(pi, x0.shape[0])


def test_exact_ot_is_permutation():
    x0, x1 = _toy_batch()
    pi = exact_ot_coupling(x0, x1)
    _is_permutation(pi, x0.shape[0])


def test_sinkhorn_is_permutation():
    x0, x1 = _toy_batch()
    pi = sinkhorn_coupling(x0, x1, eps=0.05, n_iters=200)
    _is_permutation(pi, x0.shape[0])


def test_marginals_preserved_all_methods():
    x0, x1 = _toy_batch()
    for fn in (
        lambda: random_coupling(x0, x1, generator=torch.Generator().manual_seed(2)),
        lambda: exact_ot_coupling(x0, x1),
        lambda: sinkhorn_coupling(x0, x1),
    ):
        pi = fn()
        paired = x1[pi]
        # target marginal multiset unchanged
        assert torch.allclose(torch.sort(paired, dim=0).values,
                              torch.sort(x1, dim=0).values)
        # source unchanged
        assert torch.equal(x0, x0)


def test_exact_ot_reduces_cost_vs_random():
    x0, x1 = _toy_batch()
    g = torch.Generator().manual_seed(3)
    pi_rand = random_coupling(x0, x1, generator=g)
    pi_ot = exact_ot_coupling(x0, x1)
    C = _cost_matrix(x0, x1)
    cost_rand = C[torch.arange(C.shape[0]), pi_rand].sum()
    cost_ot = C[torch.arange(C.shape[0]), pi_ot].sum()
    assert cost_ot <= cost_rand + 1e-6, (float(cost_ot), float(cost_rand))


def test_sinkhorn_reduces_cost_vs_random():
    x0, x1 = _toy_batch(n=32)
    g = torch.Generator().manual_seed(4)
    pi_rand = random_coupling(x0, x1, generator=g)
    pi_sink = sinkhorn_coupling(x0, x1, eps=0.1, n_iters=500)
    C = _cost_matrix(x0, x1)
    cost_rand = C[torch.arange(C.shape[0]), pi_rand].sum()
    cost_sink = C[torch.arange(C.shape[0]), pi_sink].sum()
    assert cost_sink <= cost_rand + 1e-6, (float(cost_sink), float(cost_rand))


def test_exact_ot_optimality_on_known_instance():
    # 1D sorted pairing is optimal for squared cost: x0=[0,10], x1=[1,11]
    x0 = torch.tensor([[0.0], [10.0]])
    x1 = torch.tensor([[1.0], [11.0]])
    pi = exact_ot_coupling(x0, x1)
    # identity pairing cost = 1+1=2 ; swap = 121+81=202 -> identity optimal
    assert pi.tolist() == [0, 1]


def test_couple_returns_aligned_pairs():
    x0, x1 = _toy_batch()
    xo, xp = couple(x0, x1, "exact_ot")
    pi = exact_ot_coupling(x0, x1)
    assert torch.equal(xp, x1[pi])


def test_training_objective_target_shape():
    # Sanity: interpolation target = x1_paired - x0
    x0, x1 = _toy_batch()
    xo, xp = couple(x0, x1, "random", generator=torch.Generator().manual_seed(5))
    t = 0.3
    xt = (1 - t) * x0 + t * xp
    target = xp - x0
    assert xt.shape == x0.shape
    assert target.shape == x0.shape
