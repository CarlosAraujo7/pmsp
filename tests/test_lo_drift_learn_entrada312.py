"""Unit tests for pmsp/lo_drift_learn.py (Entry 312): with h = 0 the static and drift-aware model learners coincide with the
frozen learners of Entry 305 repetition by repetition; a fixed policy simulated under drift matches the exact drift value."""
import numpy as np

from pmsp import lo_drift as DR
from pmsp import lo_drift_learn as DL
from pmsp import lo_exact as LX
from pmsp import lo_horizon as HZ
from pmsp import lo_ti as TI

Q = np.array([0.3, 1.0, 3.0])


def _base(n):
    Pimp, _ = LX.tables(n, (1, 2), q1=1.0)
    return Pimp[0].copy(), Pimp[1].copy()


def test_h0_matches_entry305_learners():
    n, T, R = 40, 640, 200
    P1, P2 = _base(n)
    lw = np.log(np.full(3, 1 / 3))
    qp = np.full(3, 1 / 3)
    for mine, theirs in [(0, 2), (2, 2), (1, 0), (3, 0)]:
        a = DL.sim_drift(n, T, P1, P2, Q, 0.0, mine, R, 7_100_000)
        b, _ = HZ.sim_horizon(n, T, P1, P2, Q, qp, P1, P2, Q, lw, theirs, R, 7_100_000)
        assert np.array_equal(a, b), (mine, theirs)


def test_myopic_drift_beats_static_under_drift_on_average():
    n, T, R = 50, 1000, 3000
    P1, P2 = _base(n)
    h = 8.0 / T
    s = DL.sim_drift(n, T, P1, P2, Q, h, 0, R, 7_200_000).mean()
    d = DL.sim_drift(n, T, P1, P2, Q, h, 2, R, 7_200_000).mean()
    assert d > s, (s, d)


def test_exact_oracle_bounds_learners():
    n, T = 40, 640
    P1, P2 = _base(n)
    h = 4.0 / T
    P1q = np.vstack([P1] * 3)
    P2q = np.vstack([np.minimum(1.0, q * P2) for q in Q])
    P1q[:, n] = 0.0
    P2q[:, n] = 0.0
    O = DR.oracle_value_drift(n, T, P1q, P2q, np.full(3, 1 / 3), h)
    for ag in range(6):
        m = DL.sim_drift(n, T, P1, P2, Q, h, ag, 4000, 7_300_000)
        assert m.mean() <= O + 3 * m.std() / np.sqrt(len(m)), (ag, m.mean(), O)


def test_simulated_oracle_matches_exact_drift_value():
    n, T = 40, 640
    P1, P2 = _base(n)
    for lam in (2.0, 8.0):
        h = lam / T
        P1q = np.vstack([P1] * 3)
        P2q = np.vstack([np.minimum(1.0, q * P2) for q in Q])
        P1q[:, n] = 0.0
        P2q[:, n] = 0.0
        O = DR.oracle_value_drift(n, T, P1q, P2q, np.full(3, 1 / 3), h)
        m = DL.sim_drift(n, T, P1, P2, Q, h, 6, 40000, 7_400_000)
        assert abs(m.mean() - O) < 3.5 * m.std() / np.sqrt(len(m)), (lam, m.mean(), O)
