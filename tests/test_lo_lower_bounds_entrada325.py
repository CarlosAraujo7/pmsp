"""Entrada 325: pecas das Proposicoes 3 e 4 (cec/prova_limites_inferiores_2026-12-26.md) conferidas numericamente."""
import numpy as np
import pandas as pd

from analysis.lo_patience_entrada325 import patience
from pmsp import lo_horizon as LH
from pmsp import lo_ladder as LL

Q = np.array([0.3, 1.0, 3.0])


def test_likelihood_ratio_bound_holds_on_every_path():
    rng = np.random.default_rng(0)
    for n in (50, 400):
        for _ in range(200):
            lv = np.sort(rng.integers(0, n - 1, 300))
            y = rng.random(300) < rng.random()
            f = (n - lv - 1) / (n * (n - 1))
            p0, p1 = 2 * 0.3 * f, 2 * 1.0 * f
            lr = np.where(y, np.log(p1 / p0), np.log1p(-p1) - np.log1p(-p0)).sum()
            assert lr >= -300 * 2 * 0.7 / n * (1 + 4 / n)


def test_giving_up_is_permanent_and_the_information_gain_is_zero():
    n = 200
    P1, P2 = LL.arrays(n, (1.0,))
    rng = np.random.default_rng(1)
    k = 0
    for w in rng.dirichlet([8, .3, .1], 3000):
        s = (w * Q ** 2).sum() / (w * Q).sum()
        if 2 * s >= 1:
            continue
        k += 1
        p = Q[:, None] * P2[0][None, :n - 1]
        mu = w @ p
        ms, mf = (w @ p ** 2) / mu, (w @ (p * (1 - p))) / (1 - mu)
        assert (np.maximum.reduce([mu, ms, mf]) < P1[0][:n - 1]).all()
    assert k > 100


def test_patience_is_linear_for_kg_and_log_linear_for_the_block():
    F = {(r, n): patience(r, n) for r in ("myopic", "kg", "bkg") for n in (200, 1600)}
    assert abs(F[("kg", 1600)] / 1600 - F[("kg", 200)] / 200) < 0.03
    assert abs(F[("myopic", 1600)] / 1600 - F[("myopic", 200)] / 200) < 0.03
    assert F[("bkg", 1600)] / 1600 > 1.4 * F[("bkg", 200)] / 200


def test_simulated_kg_gives_up_as_often_as_the_bound_says():
    n, T, N = 200, 16000, 20000
    P1, P2 = LL.arrays(n, (1.0,))
    P1, P2 = P1[0].copy(), P2[0].copy()
    one = np.array([1.0])
    a = LH.sim_horizon(n, T, P1, P2, one, one, P1, P2, Q, np.log(np.full(3, 1 / 3)), 0, N, 11)[1]
    F = patience("kg", n)
    assert (a <= F + 1).mean() >= (1 - 2 / n) ** F - 0.01
