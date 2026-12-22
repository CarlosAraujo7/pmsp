"""Unit tests for pmsp/lo_drift.py (Entry 311): with h = 0 every rung equals the static laboratory; the gradient of the
(t, i) value matches finite differences; the exact value with drift matches a Monte Carlo simulation; the ladder order holds."""
import numpy as np

from pmsp import lo_drift as DR
from pmsp import lo_exact as LX
from pmsp import lo_misspec as MS
from pmsp import lo_ti as TI

W3 = np.full(3, 1 / 3)


def test_static_limit():
    n, T = 30, 300
    P1, P2 = MS.truth_tables(n, "mult")
    assert abs(DR.oracle_value_drift(n, T, P1, P2, W3, 0.0) - MS.oracle_value(n, T, P1, P2, W3)) < 1e-9
    rng = np.random.default_rng(1)
    bt = TI.block_of(T, 10)
    pib = rng.random((10, n + 1))
    assert abs(DR.value_only_drift(n, T, P1, P2, W3, 0.0, pib, bt) - TI.value_only(n, T, MS.tabs_of(P1, P2), W3, pib, bt)) < 1e-9
    assert abs(DR.bayes_optimal_drift(n, T, P1, P2, W3, 0.0, G=12) - MS.bayes_optimal_value_tables(n, T, P1, P2, W3, G=12)) < 1e-9


def test_gradient_finite_differences():
    n, T, h = 15, 120, 0.02
    P1, P2 = MS.truth_tables(n, "mult")
    bt = TI.block_of(T, 6)
    rng = np.random.default_rng(2)
    pib = rng.uniform(0.2, 0.8, (6, n + 1))
    J, G = DR.value_and_grad_drift(n, T, P1, P2, W3, h, pib, bt, ckpt=37)
    for b, i in [(0, 0), (2, 3), (5, 7), (3, 1)]:
        e = 1e-6
        pp, pm = pib.copy(), pib.copy()
        pp[b, i] += e
        pm[b, i] -= e
        fd = (DR.value_only_drift(n, T, P1, P2, W3, h, pp, bt) - DR.value_only_drift(n, T, P1, P2, W3, h, pm, bt)) / (2 * e)
        assert abs(fd - G[b, i]) < 1e-5 * max(1.0, abs(fd)), (b, i, fd, G[b, i])


def test_drift_value_matches_simulation():
    n, T, h = 20, 200, 0.02
    P1, P2 = MS.truth_tables(n, "mult")
    bt = TI.block_of(T, 5)
    pib = np.tile((np.arange(n + 1) < n // 2).astype(float), (5, 1))
    v = DR.value_only_drift(n, T, P1, P2, W3, h, pib, bt)
    rng = np.random.default_rng(311)
    d0 = LX.initial_distribution(n)
    tot, R = 0.0, 6000
    for _ in range(R):
        z = rng.integers(3)
        i = rng.choice(n + 1, p=d0 / d0.sum())
        for t in range(T):
            if i < n:
                p = P2[z][i] if rng.random() < pib[bt[t], i] else P1[z][i]
                if rng.random() < p:
                    i = min(n, i + rng.geometric(0.5))
            if rng.random() < h:
                z = (z + rng.integers(1, 3)) % 3
        tot += 100.0 * i / n
    assert abs(tot / R - v) < 1.2, (tot / R, v)


def test_ladder_order_with_drift():
    n, T, h = 20, 300, 0.01
    P1, P2 = MS.truth_tables(n, "mult")
    O = DR.oracle_value_drift(n, T, P1, P2, W3, h)
    B = DR.bayes_optimal_drift(n, T, P1, P2, W3, h, G=20)
    P1m, P2m = (W3[:, None] * P1).sum(0), (W3[:, None] * P2).sum(0)
    S, _, _ = DR.ascend_drift(n, T, P1, P2, W3, h, np.repeat((P2m > P1m).astype(float)[None, :], 10, axis=0), 10, iters=60)
    assert S <= B + 0.05 and B <= O + 1e-9, (S, B, O)


def test_numba_matches_python():
    n, T, h = 25, 260, 0.015
    P1, P2 = MS.truth_tables(n, "mult")
    K = DR.switch_matrix(3, h)
    D0 = DR._init(n, W3)
    bt = TI.block_of(T, 7).astype(np.int64)
    rng = np.random.default_rng(3)
    pib = rng.random((7, n + 1))
    v_py = DR.value_only_drift(n, T, P1, P2, W3, h, pib, bt)
    v_nb = DR.value_only_drift_nb(n, T, P1, P2, D0, K, pib, bt)
    assert abs(v_py - v_nb) < 1e-9
    J1, G1 = DR.value_and_grad_drift(n, T, P1, P2, W3, h, pib, bt, ckpt=50)
    J2, G2 = DR.value_and_grad_drift_nb(n, T, P1, P2, D0, K, pib, bt, 50)
    assert abs(J1 - J2) < 1e-9 and np.abs(G1 - G2).max() < 1e-9
    assert abs(DR.oracle_value_drift(n, T, P1, P2, W3, h) - DR.oracle_value_drift_nb(n, T, P1, P2, D0, K)) < 1e-9
