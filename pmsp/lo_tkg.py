"""
pmsp/lo_tkg.py (Entrada 321, camada C da oitava revisao): knowledge gradient ao longo da TRAJETORIA (TKG).
O KG da Entrada 305 vale H * nu(i): o ganho esperado de um passo no nivel ATUAL i, repetido em todo o orcamento restante H, como se o nivel ficasse parado.
O TKG soma o ganho nos niveis que a execucao ainda vai atravessar: os niveis de i a n sao divididos em M faixas; a faixa j dura tau_j = largura / (2 r_j) passos
(2 = salto medio de uma melhora; r_j = max(P1(j), mu2(j)), a taxa gulosa sob a posterior atual), cortada quando o orcamento acaba; e o valor da observacao y do RLS_2 no nivel atual e'
    VOI = sum_j tau_j * ( E_y[ max(P1(j), mu2^y(j)) ] - max(P1(j), mu2(j)) ).
Joga o RLS_2 se mu2(i) + VOI > P1(i). O valor da informacao expira nos niveis em que nenhuma observacao muda a decisao. Sem parametro ajustado (M so' discretiza).
Sorteios identicos aos de lo_horizon.sim_horizon (agente 0), logo pareado com as Entradas 292-305.
"""
from __future__ import annotations

import numpy as np
from numba import njit

from . import lo_ctx as LC


@njit(cache=True)
def _voi(i, n, R, P1m, f, qa, post, pz, mu2, M):
    nz = qa.shape[0]
    width = (n - i) / M
    left = float(R)
    voi = 0.0
    for j in range(M):
        lev = i + int(j * width)
        if lev >= n:
            break
        p1 = P1m[lev]
        m = 0.0
        ms = 0.0
        for z in range(nz):
            v = qa[z] * f[lev]
            if v > 1.0:
                v = 1.0
            m += post[z] * v
            ms += post[z] * pz[z] * v          # E[y * p_z(lev)]
        r = p1 if p1 > m else m
        if r <= 0.0:
            break
        tau = width / (2.0 * r)
        if tau > left:
            tau = left
        mf = m - ms                            # E[(1 - y) p_z(lev)]
        a = p1 * mu2
        b = p1 * (1.0 - mu2)
        g = (a if a > ms else ms) + (b if b > mf else mf) - r
        if g > 0.0:
            voi += tau * g
        left -= tau
        if left <= 0.0:
            break
    return voi


@njit(cache=True)
def sim_tkg(n, T, P1, P2, qvals, qprob, P1m, f, qa, logw, M, nrep, seed0):
    """final[nrep] (pontos de n), a1[nrep] (decisoes no RLS_2) e q[nrep]."""
    final, a1, qs = np.zeros(nrep), np.zeros(nrep), np.zeros(nrep)
    nz = qa.shape[0]
    lw, post, pz = np.zeros(nz), np.zeros(nz), np.zeros(nz)
    for rep in range(nrep):
        np.random.seed(seed0 + rep)
        qm, i = LC._init(n, qvals, qprob)
        qs[rep] = qm
        for z in range(nz):
            lw[z] = logw[z]
        n1 = 0.0
        for t in range(T):
            if i >= n:
                break
            mx = lw.max()
            s = 0.0
            for z in range(nz):
                post[z] = np.exp(lw[z] - mx)
                s += post[z]
            mu2 = 0.0
            for z in range(nz):
                post[z] /= s
                v = qa[z] * f[i]
                pz[z] = v if v < 1.0 else 1.0
                mu2 += post[z] * pz[z]
            a = 1
            if mu2 <= P1m[i]:
                a = 1 if mu2 + _voi(i, n, T - t - 1, P1m, f, qa, post, pz, mu2, M) > P1m[i] else 0
            if a == 0:
                pt = P1[i]
            else:
                pt = min(1.0, qm * P2[i])
                n1 += 1.0
            y = np.random.random() < pt
            if a == 1:
                for z in range(nz):
                    v = min(max(pz[z], 1e-12), 1.0 - 1e-12)
                    lw[z] += np.log(v) if y else np.log(1.0 - v)
            if y:
                i = LC._jump(i, n)
        final[rep], a1[rep] = 100.0 * i / n, n1
    return final, a1, qs
