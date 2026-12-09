"""Testes do teto bayesiano exato (pmsp/lo_bamdp.py): prior concentrada = oraculo informado; DP da grade contra uma recursao exata sem grade em instancia minuscula; limites do valor."""
import functools

import numpy as np

from pmsp import lo_bamdp as BA
from pmsp import lo_exact as LX


def informed_value(n, T, q):
    P = LX.tables(n, (1, 2), q1=q)[0]
    return LX.value(n, LX.forward(n, T, P, LX.pol_dynamic(2, n, P)))


def test_point_mass_prior_equals_the_informed_oracle_and_interpolation_weights_sum_to_one():
    n, T = 12, 40
    for q in (0.3, 1.0, 3.0):
        qp = {0.3: [1, 0, 0], 1.0: [0, 1, 0], 3.0: [0, 0, 1]}[q]
        assert abs(BA.bayes_optimal_value(n, T, [0.3, 1.0, 3.0], qp, G=6) - informed_value(n, T, q)) < 1e-9
    grid, index = BA.belief_grid(6)
    pos, w = BA.interp(np.random.default_rng(0).dirichlet([1, 1, 1], size=(5, 7)), 6, index)
    assert np.allclose(w.sum(-1), 1.0) and (w >= 0).all() and pos.max() < grid.shape[0]


def exact_bayes_optimal(n, T, qvals, qprob):
    """Recursao exata (sem grade) sobre (t, i, crenca como tupla) com memoizacao: so' para instancias minusculas."""
    P1 = LX.tables(n, (1, 2), q1=1.0)[0][0]
    Pq = [LX.tables(n, (1, 2), q1=q)[0][1] for q in qvals]
    d0 = LX.initial_distribution(n)

    @functools.lru_cache(maxsize=None)
    def V(t, i, b):
        if i >= n:
            return 100.0
        if t == T:
            return 100.0 * i / n
        # expected value after an improvement at level i: i' = min(n, i + 1 + G), P(G = g) = 2^-(g+1)
        def up(tt, bb):
            tot, mass = 0.0, 0.0
            for g in range(0, n):
                pg = 0.5 ** (g + 1)
                tot += pg * V(tt, min(n, i + 1 + g), bb)
                mass += pg
            return tot + (1.0 - mass) * V(tt, n, bb)
        a0 = P1[i] * up(t + 1, b) + (1 - P1[i]) * V(t + 1, i, b)
        ps = sum(bk * pk[i] for bk, pk in zip(b, Pq))
        if ps > 0:
            bs = tuple(round(bk * pk[i] / ps, 12) for bk, pk in zip(b, Pq))
        else:
            bs = b
        bf = tuple(round(bk * (1 - pk[i]) / (1 - ps), 12) for bk, pk in zip(b, Pq)) if ps < 1 else b
        a1 = ps * up(t + 1, bs) + (1 - ps) * V(t + 1, i, bf)
        return max(a0, a1)

    b0 = tuple(float(x) for x in np.asarray(qprob, float) / np.sum(qprob))
    return float(sum(d0[i] * V(0, i, b0) for i in range(n + 1)))


def test_grid_dp_matches_the_exact_recursion_on_a_tiny_instance_and_is_bracketed():
    n, T = 6, 8
    qv, qp = [0.3, 1.0, 3.0], [1 / 3, 1 / 3, 1 / 3]
    ex = exact_bayes_optimal(n, T, qv, qp)
    g = BA.bayes_optimal_value(n, T, qv, qp, G=30)
    assert abs(g - ex) < 0.15                                                          # the belief grid interpolates a convex value function: small error
    informed = float(np.mean([informed_value(n, T, q) for q in qv]))
    class_best = max(LX.value(n, LX.forward(n, T, LX.tables(n, (1, 2), q1=1.0)[0], LX.pol_fixed(2, n, a))) for a in (0, 1))
    assert ex <= informed + 1e-9 and ex >= class_best - 1e-9                           # the Bayes optimum sits between the best fixed action and the informed oracle
