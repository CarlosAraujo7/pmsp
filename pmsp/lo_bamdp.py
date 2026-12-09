"""
pmsp/lo_bamdp.py (analise da terceira revisao cega, 2026-12-03)
===============================================================
TETO BAYESIANO EXATO do laboratorio LeadingOnes com qualidade oculta: a politica de Bayes otima (Bayes-adaptive MDP) para a prior q ~ {qvals, qprob}. O estado e' (t, i, b): instante, nivel e crenca b sobre os
valores de q (um vetor no simplex). Fatos usados (os mesmos de pmsp/lo_exact.py):
  - o resultado de uma tentativa do RLS_1 NAO depende de q, entao nao atualiza a crenca; o do RLS_2 tem probabilidade de melhora p_q(i) = min(1, q P2(i)) e atualiza a crenca por Bayes (sucesso ou falha);
  - dado um sucesso no nivel i, o novo nivel e' min(n, i + 1 + G), G com P(G >= g) = 2^-g, independente do braco, do tempo e de q.
Programacao dinamica regressiva, V_T(i, b) = 100 i / n, V_t(i, b) = max_a E[V_{t+1}(i', b')]. A crenca vive numa grade do simplex (G subdivisoes) com interpolacao linear nos vertices do triangulo da grade; como a
interpolacao e' LINEAR, ela comuta com o nucleo dos saltos (convolucao no nivel), de modo que o custo por passo e' O(n |grade|). Com uma prior concentrada num vertice, a DP e' exata e iguala o valor do oraculo informado.
O valor do teto e' V_0 integrado na distribuicao inicial do nivel, na prior (um ponto da grade se G for multiplo de 3 para a prior uniforme de tres pontos).
"""
from __future__ import annotations

import numpy as np
from scipy.signal import lfilter

from . import lo_exact as LX


def belief_grid(G: int):
    """Pontos do simplex de 3 atomos com subdivisao G: (j0, j1, j2), soma G. Devolve (pontos [m,3] em probabilidades, indice (j0, j1) -> posicao)."""
    pts = [(a, b, G - a - b) for a in range(G + 1) for b in range(G + 1 - a)]
    index = {(a, b): k for k, (a, b, _) in enumerate(pts)}
    return np.array(pts, float) / G, index


def interp(b: np.ndarray, G: int, index: dict):
    """Interpolacao linear no triangulo da grade: b [..., 3] -> (posicoes [..., 3], pesos [..., 3]); vertices fora do simplex tem peso 0."""
    u, v = b[..., 0] * G, b[..., 1] * G
    i0 = np.clip(np.floor(u + 1e-9).astype(int), 0, G)
    j0 = np.clip(np.floor(v + 1e-9).astype(int), 0, G)
    fu, fv = np.clip(u - i0, 0.0, 1.0), np.clip(v - j0, 0.0, 1.0)
    lower = (fu + fv) <= 1.0
    # vertices (a0, a1), (b0, b1), (c0, c1) and weights
    A0 = np.where(lower, i0, i0 + 1); A1 = np.where(lower, j0, j0 + 1); wA = np.where(lower, 1.0 - fu - fv, fu + fv - 1.0)
    B0 = i0 + 1; B1 = j0; wB = np.where(lower, fu, 1.0 - fv)
    C0 = i0; C1 = j0 + 1; wC = np.where(lower, fv, 1.0 - fu)
    pos = np.zeros(b.shape[:-1] + (3,), int)
    w = np.zeros(b.shape[:-1] + (3,))
    lut = np.zeros((G + 3, G + 3), int)
    for (a, c), k in index.items():
        lut[a, c] = k
    for m, (a0, a1, wt) in enumerate(((A0, A1, wA), (B0, B1, wB), (C0, C1, wC))):
        ok = (a0 >= 0) & (a1 >= 0) & (a0 + a1 <= G)
        wt = np.where(ok, np.clip(wt, 0.0, None), 0.0)
        pos[..., m] = np.where(ok, lut[np.clip(a0, 0, G + 1), np.clip(a1, 0, G + 1)], 0)
        w[..., m] = wt
    s = w.sum(axis=-1, keepdims=True)
    w = w / np.where(s > 0, s, 1.0)
    return pos, w


def kernel_axis0(V: np.ndarray, n: int) -> np.ndarray:
    """W(i, .) = E[V(min(n, i + 1 + G), .)] para i < n (W(n, .) = V(n, .)); recorrencia W(i) = 0,5 (V(i+1) + W(i+1)), W(n-1) = V(n), aplicada a todas as colunas."""
    x = np.empty((n,) + V.shape[1:])
    x[0] = V[n]
    x[1:] = 0.5 * V[n - np.arange(1, n)]
    R = lfilter([1.0], [1.0, -0.5], x, axis=0)
    W = np.empty_like(V)
    W[:n] = R[::-1]
    W[n] = V[n]
    return W


def bayes_optimal_value(n: int, T: int, qvals, qprob, G: int = 30, return_policy_at=None):
    """Valor esperado (pontos percentuais de n) da politica de Bayes otima. return_policy_at: lista de instantes em que devolver a escolha otima (0 = RLS_1, 1 = RLS_2) por (nivel, ponto da grade)."""
    qvals = np.asarray(qvals, float)
    qprob = np.asarray(qprob, float) / np.sum(qprob)
    nq = len(qvals)
    assert nq == 3, "a grade do simplex implementada e' a de tres atomos"
    grid, index = belief_grid(G)
    nb = grid.shape[0]
    P1 = LX.tables(n, (1, 2), q1=1.0)[0][0]                                   # RLS_1: nao depende de q
    Pq = np.array([LX.tables(n, (1, 2), q1=float(q))[0][1] for q in qvals])    # [nq, n+1]: P(melhora) do RLS_2 sob cada q
    Pq = Pq[:, :n]                                                             # niveis 0..n-1
    ps = np.einsum("bq,qi->ib", grid, Pq)                                      # [n, nb] prob. de melhora do RLS_2 sob a crenca
    # crencas apos sucesso e apos falha do RLS_2, por (nivel, ponto da grade)
    num_s = grid[None, :, :] * Pq.T[:, None, :]                                # [n, nb, nq]
    num_f = grid[None, :, :] * (1.0 - Pq.T[:, None, :])
    bs = num_s / np.where(ps[..., None] > 0, ps[..., None], 1.0)
    bf = num_f / np.where((1.0 - ps)[..., None] > 0, (1.0 - ps)[..., None], 1.0)
    # failure with probability zero (ps == 1): keep the belief (never used, weight 0)
    bs = np.where(ps[..., None] > 0, bs, grid[None, :, :])
    bf = np.where((1.0 - ps)[..., None] > 0, bf, grid[None, :, :])
    posS, wS = interp(bs, G, index)
    posF, wF = interp(bf, G, index)
    ii = np.arange(n)[:, None, None]
    V = np.repeat((100.0 * np.arange(n + 1) / n)[:, None], nb, axis=1)
    pol = {}
    want = set(return_policy_at or [])
    for t in range(T - 1, -1, -1):
        W = kernel_axis0(V, n)
        V0 = V[:n] + P1[:n, None] * (W[:n] - V[:n])
        succ = (wS * W[:n][ii, posS]).sum(axis=2)
        fail = (wF * V[:n][ii, posF]).sum(axis=2)
        V1 = ps * succ + (1.0 - ps) * fail
        if t in want:
            pol[t] = (V1 > V0).astype(np.int8)
        V = np.empty_like(V)
        V[:n] = np.maximum(V0, V1)
        V[n] = 100.0
    # valor na prior (ponto da grade mais proximo da prior, interpolado)
    pos0, w0 = interp(qprob[None, :], G, index)
    d0 = LX.initial_distribution(n)
    v0 = (d0[:, None] * V).sum(axis=0)                                         # [nb]: valor esperado sobre o nivel inicial, por crenca
    val = float((w0[0] * v0[pos0[0]]).sum())
    return (val, pol) if return_policy_at is not None else val
