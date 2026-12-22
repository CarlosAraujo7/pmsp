"""
pmsp/lo_lab2.py (Entrada 308, Ciclo 71: camada C3 do plano da quinta revisao cega)
=================================================================================
Segundo laboratorio: a mesma cadeia RLS_k em LeadingOnes, com a variavel oculta que muda a FORMA do retorno (verdades de pmsp/lo_misspec.truth_tables), e um modelo
ajustado SEM supor a forma: mistura de K classes latentes com um fator por classe, por operador e por faixa de niveis sobre a taxa media do operador,
M_a[z, i] = b_a(i) * g_a[z, faixa(i)], ajustado por EM aproximado (passo M de Poisson) nas execucoes de afinacao. Contem a forma multiplicativa (g constante nas faixas,
g_1 = 1) e aproxima as verdades both, shape e add.
- sim_explore_runs_full: execucoes de afinacao (operador ao acaso) com as contagens POR EXECUCAO dos dois operadores.
- em_fit: o ajuste acima (varias inicializacoes; fica a de maior verossimilhanca).
- sim_learner_tab: KG (agent 0) e Bayes-miope (agent 2) com tabelas por classe (M1, M2) e os DOIS operadores informativos; KG = gradiente do conhecimento de um passo,
  indice mu_a + (T - t - 1) nu_a (Ryzhov, Powell e Frazier 2012). Com M1 igual em todas as classes reproduz exatamente lo_misspec.sim_learner_gen (testado).
"""
from __future__ import annotations

import numpy as np
from numba import njit

from pmsp.lo_misspec import _init_idx, _jump


@njit(cache=True)
def sim_explore_runs_full(n, T, P1q, P2q, qprob, nrep, seed0):
    att1 = np.zeros((nrep, n + 1))
    suc1 = np.zeros((nrep, n + 1))
    att2 = np.zeros((nrep, n + 1))
    suc2 = np.zeros((nrep, n + 1))
    for rep in range(nrep):
        np.random.seed(seed0 + rep)
        zt, i = _init_idx(n, qprob)
        for t in range(T):
            if i >= n:
                break
            a = 1 if np.random.random() < 0.5 else 0
            pt = P1q[zt, i] if a == 0 else P2q[zt, i]
            y = np.random.random() < pt
            if a == 0:
                att1[rep, i] += 1.0
                if y:
                    suc1[rep, i] += 1.0
            else:
                att2[rep, i] += 1.0
                if y:
                    suc2[rep, i] += 1.0
            if y:
                i = _jump(i, n)
    return att1, suc1, att2, suc2


def _smooth(att, suc, min_att=200):
    m = att.shape[0]
    out = np.zeros(m)
    for i in range(m):
        h = 0
        while True:
            lo, hi = max(0, i - h), min(m, i + h + 1)
            if att[lo:hi].sum() >= min_att or (lo == 0 and hi == m):
                break
            h += 1
        out[i] = (suc[lo:hi].sum() + 0.5) / (att[lo:hi].sum() + 1.0)
    return out


def bins_of(n, nbins):
    i = np.arange(n + 1)
    return np.minimum(i * nbins // n, nbins - 1)


def _tables(base, g, bidx):
    return np.clip(base[None, :] * g[:, bidx], 1e-9, 1 - 1e-9)


def _loglik(A, S, M):
    # A, S: [R, m]; M: [K, m] -> [R, K]
    return S @ np.log(M).T + (A - S) @ np.log(1 - M).T


def em_fit(att1, suc1, att2, suc2, n, K=3, nbins=5, iters=60, n_random=4, seed=0, min_att=200):
    """Devolve dict(M1 [K, n+1], M2 [K, n+1], w [K], ll, g1 [K, nbins], g2 [K, nbins]). Nivel n (otimo) fica com probabilidade 0 nas tabelas."""
    m = n + 1
    b1 = _smooth(att1.sum(0), suc1.sum(0), min_att)
    b2 = _smooth(att2.sum(0), suc2.sum(0), min_att)
    bidx = bins_of(n, nbins)
    onehot = np.zeros((m, nbins))
    onehot[np.arange(m), bidx] = 1.0
    S1, S2 = suc1 @ onehot, suc2 @ onehot                                  # [R, nbins]
    E1, E2 = (att1 * b1[None, :]) @ onehot, (att2 * b2[None, :]) @ onehot   # expected successes with factor 1
    R = att1.shape[0]
    rng = np.random.default_rng(seed)
    inits = []
    ratio = (suc2.sum(1) + 0.5) / ((att2 * b2[None, :]).sum(1) + 0.5) / ((suc1.sum(1) + 0.5) / ((att1 * b1[None, :]).sum(1) + 0.5))
    order = np.argsort(ratio)
    r0 = np.zeros((R, K))
    for k, part in enumerate(np.array_split(order, K)):
        r0[part, k] = 1.0
    inits.append(r0)
    for _ in range(n_random):
        inits.append(rng.dirichlet(np.ones(K), size=R))
    best = None
    for resp in inits:
        for _ in range(iters):
            w = (resp.sum(0) + 1.0) / (R + K)
            g1 = (resp.T @ S1 + 0.5) / (resp.T @ E1 + 0.5)
            g2 = (resp.T @ S2 + 0.5) / (resp.T @ E2 + 0.5)
            M1, M2 = _tables(b1, g1, bidx), _tables(b2, g2, bidx)
            ll = _loglik(att1, suc1, M1) + _loglik(att2, suc2, M2) + np.log(w)[None, :]
            mx = ll.max(1, keepdims=True)
            resp = np.exp(ll - mx)
            tot = float((mx[:, 0] + np.log(resp.sum(1))).sum())
            resp /= resp.sum(1, keepdims=True)
        if best is None or tot > best["ll"]:
            M1[:, n] = 0.0
            M2[:, n] = 0.0
            best = dict(M1=np.ascontiguousarray(M1), M2=np.ascontiguousarray(M2), w=w.copy(), ll=tot, g1=g1.copy(), g2=g2.copy())
    return best


@njit(cache=True)
def sim_learner_tab(n, T, P1q, P2q, qprob, M1, M2, logw, agent, nrep, seed0):
    """Verdade (P1q, P2q, qprob); modelo do aprendiz: tabelas por classe M1, M2 [K, n+1] e log-pesos logw. agent 0 = KG, 2 = Bayes-miope.
    A crenca e' atualizada pelo resultado do operador jogado, exceto quando as linhas desse operador sao iguais em todas as classes no nivel atual (nao informa)."""
    final = np.zeros(nrep)
    a1 = np.zeros(nrep)
    nz = M1.shape[0]
    lw = np.zeros(nz)
    post = np.zeros(nz)
    for rep in range(nrep):
        np.random.seed(seed0 + rep)
        zt, i = _init_idx(n, qprob)
        for z in range(nz):
            lw[z] = logw[z]
        dirty = True
        n1 = 0.0
        for t in range(T):
            if i >= n:
                break
            if dirty:
                mx = lw[0]
                for z in range(1, nz):
                    if lw[z] > mx:
                        mx = lw[z]
                s = 0.0
                for z in range(nz):
                    post[z] = np.exp(lw[z] - mx)
                    s += post[z]
                for z in range(nz):
                    post[z] /= s
                dirty = False
            mu1 = 0.0
            mu2 = 0.0
            for z in range(nz):
                mu1 += post[z] * M1[z, i]
                mu2 += post[z] * M2[z, i]
            a = 0
            if agent == 2:
                a = 1 if mu2 > mu1 else 0
            else:
                m0 = mu1 if mu1 > mu2 else mu2
                H = T - t - 1
                idx = np.zeros(2)
                for arm in range(2):
                    pa = mu1 if arm == 0 else mu2
                    # cross moments E[M_arm M_b] and E[(1 - M_arm) M_b]
                    s1 = 0.0
                    s2 = 0.0
                    f1 = 0.0
                    f2 = 0.0
                    for z in range(nz):
                        ma = M1[z, i] if arm == 0 else M2[z, i]
                        s1 += post[z] * ma * M1[z, i]
                        s2 += post[z] * ma * M2[z, i]
                        f1 += post[z] * (1.0 - ma) * M1[z, i]
                        f2 += post[z] * (1.0 - ma) * M2[z, i]
                    if pa > 1e-15:
                        vs = (s1 if s1 > s2 else s2) / pa
                    else:
                        vs = m0
                    if pa < 1.0 - 1e-15:
                        vf = (f1 if f1 > f2 else f2) / (1.0 - pa)
                    else:
                        vf = m0
                    nu = pa * vs + (1.0 - pa) * vf - m0
                    if nu < 0.0:
                        nu = 0.0
                    # an operator whose rows coincide carries no information
                    lo = M1[0, i] if arm == 0 else M2[0, i]
                    hi = lo
                    for z in range(1, nz):
                        v = M1[z, i] if arm == 0 else M2[z, i]
                        if v < lo:
                            lo = v
                        if v > hi:
                            hi = v
                    if hi - lo <= 0.0:
                        nu = 0.0
                    idx[arm] = pa + H * nu
                a = 1 if idx[1] > idx[0] else 0
            if a == 0:
                pt = P1q[zt, i]
            else:
                pt = P2q[zt, i]
                n1 += 1.0
            u = np.random.random()
            y = u < pt
            # belief update, skipped when the played operator does not separate the classes at this level
            lo = M1[0, i] if a == 0 else M2[0, i]
            hi = lo
            for z in range(1, nz):
                v = M1[z, i] if a == 0 else M2[z, i]
                if v < lo:
                    lo = v
                if v > hi:
                    hi = v
            if hi - lo > 0.0:
                for z in range(nz):
                    v = M1[z, i] if a == 0 else M2[z, i]
                    if v > 1.0 - 1e-12:
                        v = 1.0 - 1e-12
                    if v < 1e-12:
                        v = 1e-12
                    if y:
                        lw[z] += np.log(v)
                    else:
                        lw[z] += np.log(1.0 - v)
                dirty = True
            if y:
                i = _jump(i, n)
        final[rep] = 100.0 * i / n
        a1[rep] = n1
    return final, a1
