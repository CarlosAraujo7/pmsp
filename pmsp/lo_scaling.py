"""
pmsp/lo_scaling.py (Entrada 310, camada C1 do plano da sexta revisao cega)
==========================================================================
Uma politica (t, i) EXPLICITA que classifica o valor oculto pela posicao (t, i) do estado: a "politica de faixas".

Ideia (proposicao da camada que se anula): com T = c n^2 as trajetorias de nivel das diferentes classes q se separam por
Theta(n) niveis enquanto a flutuacao e' O(sqrt(n)); entao o par (t, i) acaba revelando q e uma politica sem memoria, que so'
le' o instante e o nivel, imita o oraculo. A politica de faixas:
  1. durante t < t0 joga o RLS_2 (o operador informativo) em todos os niveis (sonda; t0 = 0 desliga a sonda);
  2. para cada classe z calcula exatamente a distribuicao progressiva d_z(t, i) sob "sonda, depois o oraculo de z" (o oraculo de z
     joga, em cada nivel, o operador de maior P(melhora) sob z, otimo pela proposicao miope);
  3. a partir de t0, em cada bloco de tempo b e nivel i, joga a acao do oraculo da classe MAP: argmax_z w_z d_z(t_b, i).
Tudo e' uma funcao de (bloco de t, i), portanto uma politica (t, i); o valor e' EXATO (pmsp/lo_ti.value_only, distribuicao progressiva
sob cada q verdadeiro, inclusive quando a classificacao erra). Logo S >= valor(faixas) e O - S <= O - valor(faixas).
"""
from __future__ import annotations

import numpy as np

from . import lo_exact as LX
from . import lo_ti as TI


def oracle_rows(P1q, P2q):
    """pib_z[i] = 1 se o RLS_2 e' a acao do oraculo de z no nivel i."""
    return [(P2q[z] > P1q[z]).astype(float) for z in range(P1q.shape[0])]


def blocks(T, t0, nblocks):
    """b(t): bloco 0 = [0, t0) se t0 > 0; depois nblocks blocos iguais em [t0, T). Devolve (bt, inicio de cada bloco)."""
    bt = np.empty(T, dtype=np.int64)
    starts = []
    off = 0
    if t0 > 0:
        bt[:t0] = 0
        starts.append(0)
        off = 1
    L = max((T - t0) // nblocks, 1)
    k = np.minimum((np.arange(T - t0)) // L, nblocks - 1)
    bt[t0:] = off + k
    for b in range(nblocks):
        starts.append(t0 + b * L)
    return bt, np.array(starts[: off + nblocks])


def band_policy(n, T, P1q, P2q, w, t0, nblocks):
    """Constroi a politica de faixas pib[bloco, i] e devolve (pib, bt)."""
    w = np.asarray(w, float)
    rows = oracle_rows(P1q, P2q)
    bt, starts = blocks(T, t0, nblocks)
    nb = len(starts)
    off = 1 if t0 > 0 else 0
    # distribuicoes d_z nos inicios dos blocos, sob "sonda, depois o oraculo de z"
    D = np.zeros((P1q.shape[0], nb, n + 1))
    probe = np.ones(n + 1)
    for z in range(P1q.shape[0]):
        d = LX.initial_distribution(n)
        bi = 0
        for t in range(T):
            if bi < nb and t == starts[bi]:
                D[z, bi] = d
                bi += 1
            row = probe if t < t0 else rows[z]
            d = TI._step(d, P1q[z], P2q[z], row, n)
    pib = np.zeros((nb, n + 1))
    if off:
        pib[0] = 1.0
    for b in range(off, nb):
        post = w[:, None] * D[:, b, :]                 # [z, i]
        zmap = np.argmax(post, axis=0)                 # MAP class per level
        unseen = post.sum(axis=0) <= 0                 # level unreachable: fall back to the class of highest prior mass at the nearest reachable level
        if unseen.any():
            reach = np.nonzero(~unseen)[0]
            if len(reach):
                nearest = reach[np.abs(np.arange(n + 1)[:, None] - reach[None, :]).argmin(axis=1)]
                zmap = np.where(unseen, zmap[nearest], zmap)
        pib[b] = np.array([rows[zmap[i]][i] for i in range(n + 1)])
    pib[:, n] = 0.0
    return pib, bt


def band_value(n, T, P1q, P2q, w, t0, nblocks):
    pib, bt = band_policy(n, T, P1q, P2q, w, t0, nblocks)
    tabs = [(np.ascontiguousarray(P1q[z]), np.ascontiguousarray(P2q[z])) for z in range(P1q.shape[0])]
    return float(TI.value_only(n, T, tabs, w, pib, bt)), pib, bt
