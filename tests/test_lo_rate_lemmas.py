"""Lemas 1 e 2 da prova O(log n) (cec/prova_taxa_log_2026-12-25.md), conferidos exatamente por programacao dinamica em instancias pequenas."""
import numpy as np
import pytest

from pmsp import lo_ladder as LL


def kernel(p, n):
    """matriz de transicao do nivel com probabilidade de melhora p[i]."""
    K = np.zeros((n + 1, n + 1))
    K[n, n] = 1.0
    for i in range(n):
        K[i, i] = 1.0 - p[i]
        for k in range(i + 1, n):
            K[i, k] = p[i] * 2.0 ** -(k - i)
        K[i, n] = p[i] * 2.0 ** -(n - i - 1)
    return K


def rates(n, q):
    P1, P2 = LL.arrays(n, (q,))
    P1, P2 = P1[0].copy(), P2[0].copy()
    P1[n] = P2[n] = 0.0
    return P2, np.maximum(P1, P2)


@pytest.mark.parametrize("n", [12, 40])
@pytest.mark.parametrize("q", [0.3, 1.0, 3.0])
def test_deficit_does_not_grow(n, q):
    _, r = rates(n, q)
    K = kernel(r, n)
    assert np.allclose(K.sum(axis=1), 1.0)
    tail = np.cumsum(K[:, ::-1], axis=1)[:, ::-1]
    assert (np.diff(tail, axis=0) >= -1e-14).all()          # nucleo monotono
    v = np.arange(n + 1.0)
    prev = np.diff(v)
    for _ in range(n * n):
        v = K @ v
        gap = np.diff(v)
        assert (gap >= -1e-12).all() and (gap <= 1.0 + 1e-12).all()   # um nivel de atraso vale no maximo um nivel
        assert gap.max() <= prev.max() + 1e-12
        prev = gap


@pytest.mark.parametrize("q", [0.3, 1.0, 3.0])
def test_probe_loss_bounded_by_probe_progress(q):
    n = 40
    p2, r = rates(n, q)
    K2, K = kernel(p2, n), kernel(r, n)
    s, T = int(2 * n * np.log(n)), n * n
    v = np.arange(n + 1.0)
    for _ in range(T - s):
        v = K @ v
    d0 = np.zeros(n + 1); d0[0] = 1.0
    dp, do = d0.copy(), d0.copy()
    for _ in range(s):
        dp, do = dp @ K2, do @ K
    lev = np.arange(n + 1.0)
    loss = do @ v - dp @ v
    assert -1e-12 <= loss <= (do - dp) @ lev + 1e-12
    assert (do - dp) @ lev <= 2.0 * s * r.max() + 1e-12
