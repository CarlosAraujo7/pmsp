"""
pmsp/lo_drift.py (Entrada 311, camada C2 redesenhada do plano da sexta revisao cega)
====================================================================================
O laboratorio com qualidade oculta que DERIVA: o valor oculto z (indice de q) segue uma cadeia de Markov durante a execucao.
A cada passo, depois da tentativa, z troca com probabilidade h para um dos outros valores (uniforme). Com h = 0 tudo se reduz
ao laboratorio estatico (testes em tests/test_lo_drift_entrada311.py).

Degraus exatos, todos sobre a distribuicao conjunta (z, i):
  oracle_value_drift  : o oraculo conhece o z ATUAL e joga o operador miope de z (otimo pela proposicao miope: a coincidencia
                        de caminhos vale para qualquer sequencia conhecida de q, e a troca nao depende das acoes);
  value_only_drift / value_and_grad_drift / ascend_drift : a melhor politica (t, i) em blocos (subida de gradiente; o gradiente
                        exato sai de uma passada progressiva da conjunta e uma regressiva do valor por z);
  bayes_optimal_drift : o Bayes-otimo (BAMDP) com a crenca sobre o z atual: atualizacao de Bayes pelo resultado, depois a
                        previsao pela cadeia (b <- b K); mesma grade e interpolacao de pmsp/lo_bamdp (G = 30).
"""
from __future__ import annotations

import numpy as np

from . import lo_bamdp as BA
from . import lo_exact as LX
from . import lo_ti as TI


def switch_matrix(nz, h):
    K = np.full((nz, nz), h / (nz - 1))
    np.fill_diagonal(K, 1.0 - h)
    return K


def _advance(D, P1q, P2q, rows, K, n):
    """Um passo da conjunta D[z, i]: tentativa com a linha rows[z] (P(RLS_2) por nivel) sob z, depois a troca de z."""
    E = np.empty_like(D)
    for z in range(D.shape[0]):
        E[z] = TI._step(D[z], P1q[z], P2q[z], rows[z], n)
    return K.T @ E


def _init(n, w0):
    d = LX.initial_distribution(n)
    return np.asarray(w0, float)[:, None] * d[None, :]


def oracle_value_drift(n, T, P1q, P2q, w0, h):
    K = switch_matrix(P1q.shape[0], h)
    rows = [(P2q[z] > P1q[z]).astype(float) for z in range(P1q.shape[0])]
    D = _init(n, w0)
    for _ in range(T):
        D = _advance(D, P1q, P2q, rows, K, n)
    return float((D.sum(axis=0) * (100.0 * np.arange(n + 1) / n)).sum())


def value_only_drift(n, T, P1q, P2q, w0, h, pib, bt):
    K = switch_matrix(P1q.shape[0], h)
    D = _init(n, w0)
    nz = P1q.shape[0]
    for t in range(T):
        row = pib[bt[t]]
        D = _advance(D, P1q, P2q, [row] * nz, K, n)
    return float((D.sum(axis=0) * (100.0 * np.arange(n + 1) / n)).sum())


def value_and_grad_drift(n, T, P1q, P2q, w0, h, pib, bt, ckpt=2000):
    nz = P1q.shape[0]
    K = switch_matrix(nz, h)
    D = _init(n, w0)
    cps = {0: D.copy()}
    for t in range(T):
        D = _advance(D, P1q, P2q, [pib[bt[t]]] * nz, K, n)
        if (t + 1) % ckpt == 0:
            cps[t + 1] = D.copy()
    Vfin = 100.0 * np.arange(n + 1) / n
    J = float((D.sum(axis=0) * Vfin).sum())
    V = np.repeat(Vfin[None, :], nz, axis=0)          # V_{t+1}[z]
    G = np.zeros_like(pib)
    dP = P2q - P1q
    seg_end = T
    while seg_end > 0:
        seg_start = ((seg_end - 1) // ckpt) * ckpt
        X = np.empty((seg_end - seg_start, nz, n + 1))
        x = cps[seg_start].copy()
        for k, t in enumerate(range(seg_start, seg_end)):
            X[k] = x
            x = _advance(x, P1q, P2q, [pib[bt[t]]] * nz, K, n)
        for t in range(seg_end - 1, seg_start - 1, -1):
            U = K @ V                                     # U[z] = sum_z' K[z, z'] V_{t+1}[z']
            row = pib[bt[t]]
            Vn = np.empty_like(V)
            for z in range(nz):
                W = TI.kernel(U[z], n)
                diff = W - U[z]
                G[bt[t]] += X[t - seg_start, z] * dP[z] * diff
                p = (1.0 - row) * P1q[z] + row * P2q[z]
                p[n] = 0.0
                Vn[z] = U[z] + p * diff
                Vn[z, n] = 100.0
            V = Vn
        seg_end = seg_start
    G[:, n] = 0.0
    return J, G


def ascend_drift(n, T, P1q, P2q, w0, h, pib0, nblocks, iters=300, tol=1e-7):
    bt = TI.block_of(T, nblocks)
    pib = np.clip(pib0.copy(), 0.0, 1.0)
    J, G = value_and_grad_drift(n, T, P1q, P2q, w0, h, pib, bt)
    hist = [J]
    eta = 0.5
    for _ in range(iters):
        g = G / (np.abs(G).max() + 1e-300)
        while eta >= 1e-9:
            new = np.clip(pib + eta * g, 0.0, 1.0)
            Jn = value_only_drift(n, T, P1q, P2q, w0, h, new, bt)
            if Jn > J + 1e-12:
                break
            eta *= 0.5
        if eta < 1e-9:
            break
        gain = Jn - J
        pib = new
        eta = min(eta * 1.5, 1.0)
        J, G = value_and_grad_drift(n, T, P1q, P2q, w0, h, pib, bt)
        hist.append(J)
        if gain < tol:
            break
    return J, pib, hist


def bayes_optimal_drift(n, T, P1q, P2q, w0, h, G=30):
    """B* com crenca sobre o z atual (3 valores): Bayes pelo resultado da tentativa e depois b <- b K."""
    w0 = np.asarray(w0, float) / np.sum(w0)
    assert P1q.shape[0] == 3
    K = switch_matrix(3, h)
    grid, index = BA.belief_grid(G)
    nb = grid.shape[0]

    def maps(Pq):
        ps = np.einsum("bq,qi->ib", grid, Pq)
        num_s = grid[None, :, :] * Pq.T[:, None, :]
        num_f = grid[None, :, :] * (1.0 - Pq.T[:, None, :])
        bs = num_s / np.where(ps[..., None] > 0, ps[..., None], 1.0)
        bf = num_f / np.where((1.0 - ps)[..., None] > 0, (1.0 - ps)[..., None], 1.0)
        bs = np.where(ps[..., None] > 0, bs, grid[None, :, :])
        bf = np.where((1.0 - ps)[..., None] > 0, bf, grid[None, :, :])
        bs = bs @ K                                    # previsao do z seguinte
        bf = bf @ K
        posS, wS = BA.interp(bs, G, index)
        posF, wF = BA.interp(bf, G, index)
        return ps, posS, wS, posF, wF

    m1 = maps(np.asarray(P1q, float)[:, :n])
    m2 = maps(np.asarray(P2q, float)[:, :n])
    ii = np.arange(n)[:, None, None]
    V = np.repeat((100.0 * np.arange(n + 1) / n)[:, None], nb, axis=1)
    # no nivel n nao ha tentativas uteis; a crenca so' muda pela cadeia, mas o valor ja' e' 100
    for t in range(T - 1, -1, -1):
        W = BA.kernel_axis0(V, n)
        vals = []
        for ps, posS, wS, posF, wF in (m1, m2):
            succ = (wS * W[:n][ii, posS]).sum(axis=2)
            fail = (wF * V[:n][ii, posF]).sum(axis=2)
            vals.append(ps * succ + (1.0 - ps) * fail)
        newV = np.empty_like(V)
        newV[:n] = np.maximum(vals[0], vals[1])
        newV[n] = 100.0
        V = newV
    pos0, wt0 = BA.interp(w0[None, :], G, index)
    d0 = LX.initial_distribution(n)
    v0 = (d0[:, None] * V).sum(axis=0)
    return float((wt0[0] * v0[pos0[0]]).sum())


# ------------------------------------------------------------------------------------------------ versoes compiladas (numba)
# Mesma matematica das funcoes acima (testadas contra elas): o espalhamento do salto e o nucleo W sao as recorrencias exatas
# de pmsp/lo_exact._spread e pmsp/lo_ti.kernel.
from numba import njit


@njit(cache=True)
def _adv_nb(D, P1q, P2q, row, K, n):
    nz = D.shape[0]
    E = np.empty_like(D)
    for z in range(nz):
        zz = 0.0
        prev_up = 0.0
        for i in range(n + 1):
            p = (1.0 - row[i]) * P1q[z, i] + row[i] * P2q[z, i] if i < n else 0.0
            up = D[z, i] * p
            E[z, i] = D[z, i] - up
        # spread: new[j] = z[j-1] (1 <= j < n), new[n] += 2 z[n-1], z[k] = 0.5 up[k] + 0.5 z[k-1]
        zz = 0.0
        for k in range(n):
            p = (1.0 - row[k]) * P1q[z, k] + row[k] * P2q[z, k]
            up = D[z, k] * p
            zz = 0.5 * up + 0.5 * zz
            if k + 1 < n:
                E[z, k + 1] += zz
            else:
                E[z, n] += 2.0 * zz
    out = np.zeros_like(D)
    for z2 in range(nz):
        for z in range(nz):
            kz = K[z, z2]
            if kz != 0.0:
                for i in range(n + 1):
                    out[z2, i] += kz * E[z, i]
    return out


@njit(cache=True)
def value_only_drift_nb(n, T, P1q, P2q, D0, K, pib, bt):
    D = D0.copy()
    for t in range(T):
        D = _adv_nb(D, P1q, P2q, pib[bt[t]], K, n)
    J = 0.0
    for z in range(D.shape[0]):
        for i in range(n + 1):
            J += D[z, i] * 100.0 * i / n
    return J


@njit(cache=True)
def value_and_grad_drift_nb(n, T, P1q, P2q, D0, K, pib, bt, ckpt):
    nz = D0.shape[0]
    ncp = T // ckpt + 1
    cps = np.empty((ncp, nz, n + 1))
    D = D0.copy()
    cps[0] = D
    for t in range(T):
        D = _adv_nb(D, P1q, P2q, pib[bt[t]], K, n)
        if (t + 1) % ckpt == 0:
            cps[(t + 1) // ckpt] = D
    J = 0.0
    for z in range(nz):
        for i in range(n + 1):
            J += D[z, i] * 100.0 * i / n
    V = np.empty((nz, n + 1))
    for z in range(nz):
        for i in range(n + 1):
            V[z, i] = 100.0 * i / n
    G = np.zeros_like(pib)
    X = np.empty((ckpt, nz, n + 1))
    U = np.empty((nz, n + 1))
    W = np.empty(n + 1)
    seg_end = T
    while seg_end > 0:
        seg_start = ((seg_end - 1) // ckpt) * ckpt
        x = cps[seg_start // ckpt].copy()
        for t in range(seg_start, seg_end):
            X[t - seg_start] = x
            x = _adv_nb(x, P1q, P2q, pib[bt[t]], K, n)
        for t in range(seg_end - 1, seg_start - 1, -1):
            for z in range(nz):
                for i in range(n + 1):
                    s = 0.0
                    for z2 in range(nz):
                        s += K[z, z2] * V[z2, i]
                    U[z, i] = s
            b = bt[t]
            for z in range(nz):
                W[n] = U[z, n]
                W[n - 1] = U[z, n]
                for i in range(n - 2, -1, -1):
                    W[i] = 0.5 * (U[z, i + 1] + W[i + 1])
                for i in range(n):
                    diff = W[i] - U[z, i]
                    G[b, i] += X[t - seg_start, z, i] * (P2q[z, i] - P1q[z, i]) * diff
                    p = (1.0 - pib[b, i]) * P1q[z, i] + pib[b, i] * P2q[z, i]
                    V[z, i] = U[z, i] + p * diff
                V[z, n] = 100.0
        seg_end = seg_start
    for b in range(G.shape[0]):
        G[b, n] = 0.0
    return J, G


@njit(cache=True)
def oracle_value_drift_nb(n, T, P1q, P2q, D0, K):
    nz = D0.shape[0]
    D = D0.copy()
    rows = np.zeros((nz, n + 1))
    for z in range(nz):
        for i in range(n):
            rows[z, i] = 1.0 if P2q[z, i] > P1q[z, i] else 0.0
    for t in range(T):
        E = np.zeros_like(D)
        for z in range(nz):
            single = np.zeros((1, n + 1))
            single[0] = D[z]
            Kid = np.ones((1, 1))
            E[z] = _adv_nb(single, P1q[z:z + 1], P2q[z:z + 1], rows[z], Kid, n)[0]
        D = np.zeros_like(D)
        for z2 in range(nz):
            for z in range(nz):
                D[z2] += K[z, z2] * E[z]
    J = 0.0
    for z in range(nz):
        for i in range(n + 1):
            J += D[z, i] * 100.0 * i / n
    return J


def ascend_drift_nb(n, T, P1q, P2q, w0, h, pib0, nblocks, iters=300, tol=1e-7, ckpt=2000):
    K = switch_matrix(P1q.shape[0], h)
    D0 = _init(n, w0)
    P1q = np.ascontiguousarray(P1q, float)
    P2q = np.ascontiguousarray(P2q, float)
    bt = TI.block_of(T, nblocks).astype(np.int64)
    pib = np.clip(pib0.copy(), 0.0, 1.0)
    J, G = value_and_grad_drift_nb(n, T, P1q, P2q, D0, K, pib, bt, ckpt)
    hist = [J]
    eta = 0.5
    for _ in range(iters):
        g = G / (np.abs(G).max() + 1e-300)
        while eta >= 1e-9:
            new = np.clip(pib + eta * g, 0.0, 1.0)
            Jn = value_only_drift_nb(n, T, P1q, P2q, D0, K, new, bt)
            if Jn > J + 1e-12:
                break
            eta *= 0.5
        if eta < 1e-9:
            break
        gain = Jn - J
        pib = new
        eta = min(eta * 1.5, 1.0)
        J, G = value_and_grad_drift_nb(n, T, P1q, P2q, D0, K, pib, bt, ckpt)
        hist.append(J)
        if gain < tol:
            break
    return J, pib, hist
