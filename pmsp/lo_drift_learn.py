"""
pmsp/lo_drift_learn.py (Entrada 312: aprendizes no laboratorio com qualidade oculta que deriva)
==============================================================================================
Simulacao de aprendizes quando o indice z da qualidade oculta troca durante a execucao (cadeia de pmsp/lo_drift: depois de cada
tentativa, z troca com probabilidade h para um dos outros dois valores, uniforme). Verdade multiplicativa: P(melhora | RLS_1) = P1[i]
(nao depende de z, logo o RLS_1 nao informa), P(melhora | RLS_2) = min(1, q_z P2[i]).

Aprendizes (todos com as tabelas verdadeiras e os tres valores de q; o que muda e' o modelo de deriva e a regra de decisao):
  0  myopic_static  Bayes-miope que supoe q FIXO (posteriori dos Entradas 303/305, sem previsao);
  1  kg_static      KG online da Entrada 305 (horizonte H = T - t - 1), q suposto fixo;
  2  myopic_drift   Bayes-miope com o modelo de deriva verdadeiro: depois de cada passo b <- b K;
  3  kg_drift       KG com o modelo de deriva: o ganho de informacao nu e' calculado com a crenca prevista e multiplicado pelo
                    horizonte EFETIVO sum_{k<H} (1 - 1.5 h)^k (1.5 h e' a taxa com que a informacao sobre o z atual decai: o segundo
                    autovalor de K e' 1 - 1.5 h); com h = 0 e' exatamente o kg_static;
  4  ctx_ts         Thompson contextual generico (Beta(1,1) por operador e faixa de nivel, 10 faixas), sem esquecimento;
  6  oracle         (validacao) conhece o z atual e joga o operador miope de z: a media deve bater com lo_drift.oracle_value_drift;
  5  ctx_ts_disc    o mesmo com esquecimento exponencial: a cada passo as contagens de TODAS as celulas sao multiplicadas por
                    gamma = 1 - 1.5 h (memoria da ordem do tempo de mistura da cadeia; com h = 0 e' o ctx_ts).
Pareamento: a semente da repeticao r e' seed0 + r e os tres primeiros sorteios sao os de pmsp/lo_ctx._init (mesmo z inicial e
mesmo nivel inicial em todos os aprendizes); as trocas e os resultados usam o mesmo gerador depois disso (nao pareados entre
aprendizes, porque o numero de sorteios por passo difere).
"""
from __future__ import annotations

import numpy as np
from numba import njit

AGENTS = {"myopic_static": 0, "kg_static": 1, "myopic_drift": 2, "kg_drift": 3, "ctx_ts": 4, "ctx_ts_disc": 5, "oracle": 6}


@njit(cache=True)
def _init_z(n, nz):
    u = np.random.random()
    acc = 0.0
    qi = 0
    for z in range(nz):
        acc += 1.0 / nz
        if u <= acc:
            qi = z
            break
        qi = z
    u = np.random.random()
    if u <= 0.0:
        u = 1e-300
    g = int(np.floor(-np.log2(u)))
    i = g if g < n else n
    np.random.randint(0, 2)
    return qi, i


@njit(cache=True)
def _jump(i, n):
    u = np.random.random()
    if u <= 0.0:
        u = 1e-300
    g = int(np.floor(-np.log2(u)))
    j = i + 1 + g
    if j > n:
        j = n
    return j


@njit(cache=True)
def sim_drift(n, T, P1, P2, qvals, h, agent, nrep, seed0, nbins=10):
    nz = qvals.shape[0]
    final = np.zeros(nrep)
    post = np.zeros(nz)
    pz = np.zeros(nz)
    tmp = np.zeros(nz)
    alpha = np.ones((2, nbins))
    beta = np.ones((2, nbins))
    rate = 1.5 * h
    gamma = 1.0 - rate
    for rep in range(nrep):
        np.random.seed(seed0 + rep)
        z, i = _init_z(n, nz)
        for k in range(nz):
            post[k] = 1.0 / nz
        for a_ in range(2):
            for b_ in range(nbins):
                alpha[a_, b_] = 1.0
                beta[a_, b_] = 1.0
        for t in range(T):
            if i >= n:
                break
            p1 = P1[i]
            a = 0
            if agent == 6:
                v = qvals[z] * P2[i]
                a = 1 if v > p1 else 0
            elif agent <= 3:
                mu2 = 0.0
                for k in range(nz):
                    v = qvals[k] * P2[i]
                    if v > 1.0:
                        v = 1.0
                    pz[k] = v
                    mu2 += post[k] * v
                if agent == 0 or agent == 2:
                    a = 1 if mu2 > p1 else 0
                else:
                    m0 = p1 if p1 > mu2 else mu2
                    ss = 0.0
                    sf = 0.0
                    for k in range(nz):
                        ss += post[k] * pz[k] * pz[k]
                        sf += post[k] * pz[k] * (1.0 - pz[k])
                    mus = ss / mu2 if mu2 > 1e-15 else mu2
                    muf = sf / (1.0 - mu2) if mu2 < 1.0 - 1e-15 else mu2
                    nu = mu2 * (p1 if p1 > mus else mus) + (1.0 - mu2) * (p1 if p1 > muf else muf) - m0
                    if nu < 0.0:
                        nu = 0.0
                    H = T - t - 1
                    if agent == 3 and rate > 0.0:
                        Heff = (1.0 - gamma ** H) / rate
                    else:
                        Heff = H
                    a = 1 if mu2 + Heff * nu > p1 else 0
            else:
                b = (i * nbins) // n
                if b >= nbins:
                    b = nbins - 1
                s0 = np.random.beta(alpha[0, b], beta[0, b])
                s1 = np.random.beta(alpha[1, b], beta[1, b])
                a = 1 if s1 > s0 else 0
            if a == 0:
                pt = p1
            else:
                pt = qvals[z] * P2[i]
                if pt > 1.0:
                    pt = 1.0
            y = np.random.random() < pt
            if agent == 6:
                pass
            elif agent <= 3:
                if a == 1:
                    s = 0.0
                    for k in range(nz):
                        v = pz[k]
                        if v > 1.0 - 1e-12:
                            v = 1.0 - 1e-12
                        if v < 1e-12:
                            v = 1e-12
                        tmp[k] = post[k] * (v if y else 1.0 - v)
                        s += tmp[k]
                    for k in range(nz):
                        post[k] = tmp[k] / s
                if (agent == 2 or agent == 3) and h > 0.0:
                    for k in range(nz):
                        tmp[k] = post[k] * (1.0 - h)
                    for k in range(nz):
                        for k2 in range(nz):
                            if k2 != k:
                                tmp[k2] += post[k] * h / (nz - 1)
                    for k in range(nz):
                        post[k] = tmp[k]
            else:
                if agent == 5 and h > 0.0:
                    for a_ in range(2):
                        for b_ in range(nbins):
                            alpha[a_, b_] = 1.0 + gamma * (alpha[a_, b_] - 1.0)
                            beta[a_, b_] = 1.0 + gamma * (beta[a_, b_] - 1.0)
                b = (i * nbins) // n
                if b >= nbins:
                    b = nbins - 1
                if y:
                    alpha[a, b] += 1.0
                else:
                    beta[a, b] += 1.0
            if y:
                i = _jump(i, n)
            if h > 0.0 and np.random.random() < h:
                z = (z + 1 + np.random.randint(0, nz - 1)) % nz
        final[rep] = 100.0 * i / n
    return final
