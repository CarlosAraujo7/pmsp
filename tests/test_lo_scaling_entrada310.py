"""Unit tests for pmsp/lo_scaling.py (Entry 310): the band policy is a (t, i) policy whose exact value matches
an independent Monte Carlo simulation of the level chain, and it never exceeds the oracle."""
import numpy as np

from pmsp import lo_exact as LX
from pmsp import lo_misspec as MS
from pmsp import lo_scaling as SC


def _simulate(n, T, P1q, P2q, w, pib, bt, nrep, seed):
    rng = np.random.default_rng(seed)
    d0 = LX.initial_distribution(n)
    tot = 0.0
    for _ in range(nrep):
        z = rng.choice(len(w), p=w)
        i = rng.choice(n + 1, p=d0 / d0.sum())
        for t in range(T):
            if i >= n:
                break
            p = P2q[z][i] if rng.random() < pib[bt[t], i] else P1q[z][i]
            if rng.random() < p:
                g = rng.geometric(0.5) - 1  # P(G >= g) = 2^-g
                i = min(n, i + 1 + g)
        tot += 100.0 * i / n
    return tot / nrep


def test_band_value_matches_simulation():
    n, T, w = 20, 160, np.full(3, 1 / 3)
    P1, P2 = MS.truth_tables(n, "mult")
    v, pib, bt = SC.band_value(n, T, P1, P2, w, int(n ** 1.25), 20)
    assert set(np.unique(pib)) <= {0.0, 1.0}
    sim = _simulate(n, T, P1, P2, w, pib, bt, 6000, 310)
    assert abs(sim - v) < 1.2, (sim, v)  # ~4 standard errors of the simulated mean


def test_band_below_oracle_and_blocks():
    n, T, w = 40, 640, np.full(3, 1 / 3)
    P1, P2 = MS.truth_tables(n, "mult")
    O = MS.oracle_value(n, T, P1, P2, w)
    for t0 in (0, int(n ** 1.25), int(n ** 1.5)):
        v, pib, bt = SC.band_value(n, T, P1, P2, w, t0, 30)
        assert v <= O + 1e-9
        assert len(bt) == T and bt.min() == 0 and bt.max() == pib.shape[0] - 1
        if t0 > 0:
            assert (pib[0, :n] == 1.0).all() and (bt[:t0] == 0).all()
