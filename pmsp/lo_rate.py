"""
pmsp/lo_rate.py (Entrada 319, camada C da oitava revisao): limite inferior exato de S (e portanto superior de O - S) com blocos finos, para n ate' 3200.
Politica (t, i) de faixas da Entrada 310 (sonda RLS_2 por t0 passos; depois, em cada bloco, a acao do oraculo do q mais provavel dado o nivel, sob "sonda e depois o oraculo de q"),
em numba e com nblocks proporcional a n (na 310 eram 200 blocos fixos, ou seja, varios niveis por bloco em n grande).
"""
from __future__ import annotations

import numpy as np
from numba import njit

from . import lo_drift as DR
from . import lo_ladder as LL


@njit(cache=True)
def _step1(d, p, n):
    """um passo da distribuicao de nivel com probabilidade de melhora p[i] (in place)."""
    z = 0.0
    for k in range(n):
        up = d[k] * p[k]
        carry = z                      # z[k-1]: massa que chega em k
        z = 0.5 * up + 0.5 * z
        d[k] = d[k] - up + (carry if k > 0 else 0.0)
    d[n] += 2.0 * z


@njit(cache=True)
def _snapshots(d0, t0, starts, T, p_probe, p_orc, n):
    out = np.empty((len(starts), n + 1))
    d = d0.copy()
    b = 0
    for t in range(T):
        if b < len(starts) and t == starts[b]:
            out[b] = d
            b += 1
        _step1(d, p_probe if t < t0 else p_orc, n)
    return out, d


@njit(cache=True)
def _run_policy(d0, t0, starts, T, p_probe, Pact, n):
    """Pact[b, i]: probabilidade de melhora no bloco b sob este q."""
    d = d0.copy()
    b = -1
    for t in range(T):
        while b + 1 < len(starts) and t >= starts[b + 1]:
            b += 1
        _step1(d, p_probe if t < t0 else Pact[b], n)
    return d


def band(n, T, qvals, w, t0, nblocks):
    """(O, valor da politica de faixas), em pontos de n."""
    P1, P2 = LL.arrays(n, qvals)
    P1, P2 = P1.copy(), P2.copy()
    P1[:, n] = P2[:, n] = 0.0
    lev = 100.0 * np.arange(n + 1) / n
    d0 = DR._init(n, np.ones(1))[0]
    starts = np.unique(np.linspace(t0, T, nblocks, endpoint=False).astype(np.int64))
    D, O = [], 0.0
    for z in range(len(qvals)):
        orc = np.maximum(P1[z], P2[z])
        O += w[z] * float(_snapshots(d0, 0, starts[:0], T, orc, orc, n)[1] @ lev)
        D.append(_snapshots(d0, t0, starts, T, P2[z], orc, n)[0])
    D = np.stack(D) * np.asarray(w)[:, None, None]
    zmap = D.argmax(axis=0)
    dead = D.sum(axis=0) <= 1e-300
    for b in np.nonzero(dead.any(axis=1))[0]:
        reach = np.nonzero(~dead[b])[0]
        idx = np.nonzero(dead[b])[0]
        zmap[b, idx] = zmap[b, reach[np.abs(idx[:, None] - reach[None, :]).argmin(axis=1)]]
    use2 = P2 > P1
    act2 = use2[zmap, np.arange(n + 1)[None, :]]
    S = 0.0
    for z in range(len(qvals)):
        S += w[z] * float(_run_policy(d0, t0, starts, T, P2[z], np.where(act2, P2[z][None, :], P1[z][None, :]), n) @ lev)
    return O, S
