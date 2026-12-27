"""Entrada 324: a regra em bloco contra uma conta direta com scipy; politicas viaveis (abaixo do oraculo); GRG com tau >= T fica num operador so'."""
import numpy as np
from scipy.stats import binom

from pmsp import lo_block as BK
from pmsp import lo_ladder as LL
from pmsp import lo_misspec as MS

Q, W = np.array([0.3, 1.0, 3.0]), np.full(3, 1 / 3)


def tables(n):
    P1, P2 = LL.arrays(n, (1.0,))
    return P1[0].copy(), P2[0].copy()


def direct(i, n, H, P1, P2, post):
    p = Q * P2[i]
    mu = post @ p
    m = 1
    while m <= min(H, 8 * n):
        k = np.arange(m + 1)
        J = post[:, None] * binom.pmf(k[None, :], m, p[:, None])
        ev = np.maximum(P1[i] * J.sum(0), p @ J).sum()
        if (H - m) * (ev - max(P1[i], mu)) > m * (P1[i] - mu):
            return True
        m *= 2
    return False


def test_rule_matches_direct_computation():
    n = 50
    P1, P2 = tables(n)
    rng = np.random.default_rng(1)
    seen = set()
    for _ in range(300):
        i, H, post = int(rng.integers(0, n - 2)), int(rng.integers(1, 1000)), rng.dirichlet([2, .5, .3])
        p = Q * P2[i]
        if post @ p > P1[i]:
            continue
        r = BK.explore(0, i, n, H, P1, P2, Q, post, p, float(post @ p), 1, np.zeros(1), np.zeros(1, np.int64), np.zeros(3))
        assert r == direct(i, n, H, P1, P2, post)
        seen.add(r)
    assert seen == {True, False}


def test_below_the_oracle():
    n, T = 40, 640
    P1, P2 = tables(n)
    O = MS.oracle_value(n, T, *MS.truth_tables(n, "mult"), W)
    for x, _, q in (BK.sim_block(0, n, T, P1, P2, Q, W, 1, 20000, 5), BK.sim_block(1, n, T, P1, P2, Q, W, 12, 20000, 5), BK.sim_grg(n, T, P1, P2, Q, W, 80, 20000, 5)):
        m, hw = BK.strat(x, q, Q, W)
        assert m < O + 2 * hw


def test_grg_single_operator():
    n, T = 30, 300
    P1, P2 = tables(n)
    x, n2, _ = BK.sim_grg(n, T, P1, P2, Q, W, T + 1, 500, 5)
    assert set(np.unique(n2)) <= set(range(T + 1)) and ((n2 == 0) | (n2 == T) | (x == 100)).all()
