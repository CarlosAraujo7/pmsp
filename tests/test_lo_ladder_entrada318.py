"""Entrada 318: nucleos da escada de memoria contra a versao em Python, e o controle de q conhecido (V(t,i) = V(i) = oraculo)."""
import numpy as np

from pmsp import lo_ladder as LL
from pmsp import lo_ti as TI

QV, QP = (0.3, 1.0, 3.0), np.full(3, 1 / 3)


def test_value_matches_python():
    n, T, nb = 20, 160, 4
    rng = np.random.default_rng(0)
    pib = rng.random((nb, n + 1))
    C = LL.ctx(n, T, QV, QP, nb)
    ref = TI.value_only(n, T, TI.tables_q(n, QV), QP, pib, TI.block_of(T, nb))
    assert abs(LL.value(n, T, C, pib) - ref) < 1e-9


def test_known_quality_time_adds_nothing():
    n, T, nb = 30, 360, 6
    for q in QV:
        P1, P2 = LL.arrays(n, (q,))
        my = (P2[0] > P1[0]).astype(float)
        vi = LL.value(n, T, LL.ctx(n, T, (q,), (1.0,), 1), my[None, :])
        C = LL.ctx(n, T, (q,), (1.0,), nb)
        rng = np.random.default_rng(1)
        best = max(LL.ascend(n, T, C, p0, iters=400)[0] for p0 in (np.full((nb, n + 1), 0.5), rng.random((nb, n + 1)), np.repeat(my[None, :], nb, 0)))
        assert best <= vi + 1e-9
        assert best > vi - 0.05


def test_ladder_order_and_tied_ascent():
    n, T, nb = 30, 360, 6
    C, C1 = LL.ctx(n, T, QV, QP, nb), LL.ctx(n, T, QV, QP, 1)
    vs, k = LL.switch_scan(n, T, C, nb)
    p0 = np.zeros((nb, n + 1)); p0[:k] = 1.0
    vt, pt, _ = LL.ascend(n, T, C, p0, tie_levels=True)
    vth, th = LL.threshold_scan(n, T, C1)
    vi, pi, _ = LL.ascend(n, T, C1, (np.arange(n + 1) < th).astype(float)[None, :])
    a, _, _ = LL.ascend(n, T, C, pt)
    b, _, _ = LL.ascend(n, T, C, np.repeat(pi, nb, 0))
    assert vt >= vs - 1e-12 and vi >= vth - 1e-12
    assert np.allclose(pt[:, :1], pt)
    assert a >= vt - 1e-12 and b >= vi - 1e-12
    assert abs(LL.value(n, T, LL.ctx(n, T, QV, QP, 2 * nb), LL.refine(pt, 2)) - vt) < 1e-9
