"""
pmsp/lo_ti.py (Entrada 300, Ciclo 63: laboratorio 2, a escada de informacao)
===========================================================================
A MELHOR POLITICA OFFLINE COM REALIMENTACAO DE ESTADO do laboratorio LeadingOnes com qualidade oculta: pi[b, i] = P(jogar o RLS_2) em funcao do BLOCO de tempo b (T dividido em `nblocks` blocos iguais) e do
nivel i, otimizada para a media sobre q (prior {qvals, qprob}) do nivel final esperado. Nao aprende durante a execucao: usa o instante e o nivel, mas nao a historia de sucessos e falhas.

Metodo (o mesmo do piloto analysis/pilots_20261203/pilot_ti_policy.py, agora com blocos de tempo para caber em T grande): o valor de uma politica sob q fixo e' exato (distribuicao progressiva do nivel), o objetivo
J(pi) = sum_q w_q E_q[nivel final] e' multilinear nas entradas de pi, e o gradiente sai de uma passada progressiva (distribuicoes d_t) e uma regressiva (valores V_t):
    dJ/dpi[t, i] = sum_q w_q d^q_t(i) (P2^q(i) - P1(i)) (W^q_{t+1}(i) - V^q_{t+1}(i)),  W(i) = E[V(min(n, i + 1 + G))],
somado dentro de cada bloco. Para nao guardar d_t para todo t (T x (n+1) por q), guardam-se pontos de controle a cada `ckpt` passos e a passada regressiva recalcula cada segmento. Subida de gradiente projetada com
busca de passo (backtracking), a partir de varios pontos iniciais (o melhor cronograma de tempo e a politica miope com as tabelas da media das classes); o objetivo nao e' concavo, entao o valor encontrado e' um
LIMITE INFERIOR da melhor politica (t, i) em blocos (e a politica usa o modelo e a prior: e' um limite SUPERIOR do que uma afinacao offline por dados alcancaria).
"""
from __future__ import annotations

import time

import numpy as np
from scipy.signal import lfilter

from . import lo_exact as LX


def tables_q(n, qvals):
    """[(P1, P2_q)] por valor de q: P(melhora) do RLS_1 e do RLS_2 (este multiplicado por q, truncado em 1)."""
    out = []
    for q in qvals:
        Pimp, _ = LX.tables(n, (1, 2), q1=float(q))
        out.append((np.ascontiguousarray(Pimp[0]), np.ascontiguousarray(Pimp[1])))
    return out


def kernel(V, n):
    """W(i) = E[V(min(n, i+1+G))] para i < n (P(G >= g) = 2^-g); W(n) = V(n). Recorrencia W(i) = 0,5 (V(i+1) + W(i+1)), W(n-1) = V(n)."""
    x = np.empty(n)
    x[0] = V[n]
    x[1:] = 0.5 * V[n - np.arange(1, n)]
    R = lfilter([1.0], [1.0, -0.5], x)
    W = np.empty(n + 1)
    W[:n] = R[::-1]
    W[n] = V[n]
    return W


def block_of(T, nblocks):
    """b(t) para t = 0..T-1 (blocos iguais, o ultimo absorve o resto)."""
    L = T // nblocks
    return np.minimum(np.arange(T) // max(L, 1), nblocks - 1)


def _step(d, P0, P1, row, n):
    p = (1.0 - row) * P0 + row * P1
    p[n] = 0.0
    up = d * p
    return d - up + LX._spread(n, up[:n])


def value_only(n, T, tabs, w, pib, bt):
    J = 0.0
    V = 100.0 * np.arange(n + 1) / n
    for (P0, P1), wq in zip(tabs, w):
        d = LX.initial_distribution(n)
        for t in range(T):
            d = _step(d, P0, P1, pib[bt[t]], n)
        J += wq * float((d * V).sum())
    return J


def value_and_grad(n, T, tabs, w, pib, bt, ckpt=2000):
    J = 0.0
    G = np.zeros_like(pib)
    Vfin = 100.0 * np.arange(n + 1) / n
    for (P0, P1), wq in zip(tabs, w):
        d = LX.initial_distribution(n)
        cps = {0: d.copy()}
        for t in range(T):
            d = _step(d, P0, P1, pib[bt[t]], n)
            if (t + 1) % ckpt == 0:
                cps[t + 1] = d.copy()
        J += wq * float((d * Vfin).sum())
        V = Vfin.copy()
        dP = P1 - P0
        seg_end = T
        while seg_end > 0:
            seg_start = ((seg_end - 1) // ckpt) * ckpt
            D = np.empty((seg_end - seg_start, n + 1))
            x = cps[seg_start].copy()
            for k, t in enumerate(range(seg_start, seg_end)):
                D[k] = x
                x = _step(x, P0, P1, pib[bt[t]], n)
            for t in range(seg_end - 1, seg_start - 1, -1):
                W = kernel(V, n)
                diff = W - V
                G[bt[t]] += wq * D[t - seg_start] * dP * diff
                row = pib[bt[t]]
                p = (1.0 - row) * P0 + row * P1
                p[n] = 0.0
                V = V + p * diff
                V[n] = 100.0
            seg_end = seg_start
    G[:, n] = 0.0
    return J, G


def ascend(n, T, tabs, w, pib0, nblocks, iters=300, tol=1e-7, log=None):
    """Subida de gradiente projetada com busca de passo, de pib0 [nblocks, n+1]. Devolve (J, pib, historico)."""
    bt = block_of(T, nblocks)
    pib = np.clip(pib0.copy(), 0.0, 1.0)
    J, G = value_and_grad(n, T, tabs, w, pib, bt)
    hist = [J]
    eta = 0.5
    t0 = time.time()
    for it in range(iters):
        g = G / (np.abs(G).max() + 1e-300)
        Jn = -np.inf
        while eta >= 1e-9:
            new = np.clip(pib + eta * g, 0.0, 1.0)
            Jn = value_only(n, T, tabs, w, new, bt)
            if Jn > J + 1e-12:
                break
            eta *= 0.5
        if eta < 1e-9:
            break
        gain = Jn - J
        pib, J = new, Jn
        eta = min(eta * 1.5, 1.0)
        J, G = value_and_grad(n, T, tabs, w, pib, bt)
        hist.append(J)
        if log is not None and it % 10 == 0:
            log(f"    it {it:3d}  J = {J:.4f}  eta = {eta:.4f}  {time.time() - t0:.0f}s")
        if gain < tol:
            break
    return J, pib, hist


def start_schedule(n, nblocks, T, a1, a2, s):
    """O cronograma de tempo (a1 ate' o instante s, depois a2) como politica em blocos (o bloco que contem s recebe a fracao do bloco antes de s)."""
    bt = block_of(T, nblocks)
    pib = np.zeros((nblocks, n + 1))
    for b in range(nblocks):
        ts = np.nonzero(bt == b)[0]
        frac = float(np.mean(ts < s))
        pib[b, :] = frac * a1 + (1.0 - frac) * a2
    return pib


def start_class_myopic(n, nblocks, qvals, qprob):
    """Politica miope com as tabelas da media das classes (RLS_2 onde a P(melhora) media sobre q supera a do RLS_1), igual em todos os blocos."""
    tabs = tables_q(n, qvals)
    P1 = tabs[0][0]
    P2m = sum(wq * P2 for (_, P2), wq in zip(tabs, qprob))
    pib = np.repeat((P2m > P1).astype(float)[None, :], nblocks, axis=0)
    return pib
