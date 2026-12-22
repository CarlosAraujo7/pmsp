"""
pmsp/lo_misspec.py (Entrada 307, Ciclo 70: o KG ajustado com o modelo ERRADO, camada C1 do plano da quinta revisao cega)
=====================================================================================================================
Nas Entradas 302-305 o modelo ajustado nas execucoes de afinacao (pmsp/lo_plugin.py: P1m por nivel, P2_r(i) = min(1, q_r f(i))) tem a MESMA forma da verdade (o fator oculto multiplica so' o RLS_2).
Os quatro revisores da quinta revisao cega pediram o teste com a forma errada. Aqui a verdade e' GENERICA: tabelas por valor oculto z,
    P1q[z, i] = P(melhora do RLS_1 no nivel i | z),  P2q[z, i] = P(melhora do RLS_2 | z),  z ~ qprob,
e o aprendiz continua com o modelo multiplicativo ajustado. Os degraus exatos sob a verdade generica:
  - (t, i): pmsp/lo_ti.ascend aceita tabelas por z (ja' e' generico);
  - B*: programacao dinamica com os DOIS operadores informativos (bayes_optimal_value_tables; com P1q igual para todo z ela reproduz pmsp/lo_bamdp.bayes_optimal_value);
  - oraculo: a politica miope sob cada z e' otima (proposicao do artigo: o salto nao depende do operador), avaliada exatamente.
Simuladores (numba; sorteios na MESMA ordem de pmsp/lo_ctx._init / lo_horizon / lo_matched, de modo que, com a verdade multiplicativa, tudo reproduz as Entradas 303 e 305 repeticao a repeticao):
  sim_explore_runs_gen (afinacao com operador ao acaso), sim_learner_gen (agente 0 KG, 2 Bayes-miope, com o modelo (P1m, f, qa, logw)), sim_policy_bits_gen (a politica B* planejada no modelo ajustado).
"""
from __future__ import annotations

import numpy as np
from numba import njit

from . import lo_bamdp as BA
from . import lo_exact as LX
from . import lo_ti as TI


# ------------------------------------------------------------------------------------------------ verdades
def truth_tables(n, kind, qvals=(0.3, 1.0, 3.0)):
    """Tabelas [nz, n+1] (P1q, P2q) da verdade `kind`:
    mult  : a verdade das Entradas 292-305 (P1 igual para todo z; P2 vezes q, truncado em 1);
    both  : q age nos DOIS operadores, em sentidos opostos: P1 * q^(-1/2), P2 * q (o RLS_1 tambem informa sobre q);
    shape : q muda a FORMA do RLS_2: P2(i) * q^(2 i / n - 1) (q > 1 ajuda no fim e atrapalha no inicio; no meio da cadeia nao ha' efeito);
    add   : efeito ADITIVO no RLS_2: P2(i) + 0.15 (q - 1) / (q + 1) (truncado em [0, 1]), o mesmo deslocamento em todos os niveis."""
    Pimp, _ = LX.tables(n, (1, 2), q1=1.0)
    P1, P2 = Pimp[0].copy(), Pimp[1].copy()
    i = np.arange(n + 1)
    P1q, P2q = [], []
    for q in qvals:
        if kind == "mult":
            a, b = P1, np.minimum(1.0, q * P2)
        elif kind == "both":
            a, b = np.minimum(1.0, P1 * q ** -0.5), np.minimum(1.0, q * P2)
        elif kind == "shape":
            a, b = P1, np.minimum(1.0, P2 * q ** (2.0 * i / n - 1.0))
        elif kind == "add":
            a, b = P1, np.clip(P2 + 0.15 * (q - 1.0) / (q + 1.0), 0.0, 1.0)
        else:
            raise ValueError(kind)
        a, b = a.copy(), b.copy()
        a[n] = 0.0
        b[n] = 0.0
        P1q.append(a); P2q.append(b)
    return np.ascontiguousarray(np.array(P1q)), np.ascontiguousarray(np.array(P2q))


def tabs_of(P1q, P2q):
    return [(np.ascontiguousarray(P1q[z]), np.ascontiguousarray(P2q[z])) for z in range(P1q.shape[0])]


# ------------------------------------------------------------------------------------------------ degraus exatos
def oracle_value(n, T, P1q, P2q, qprob):
    """Oraculo informado: sob cada z joga o operador de maior P(melhora) no nivel (otimo pela proposicao), valor exato."""
    bt = TI.block_of(T, 1)
    J = 0.0
    for z in range(P1q.shape[0]):
        pib = (P2q[z] > P1q[z]).astype(float)[None, :]
        J += qprob[z] * TI.value_only(n, T, [(P1q[z], P2q[z])], [1.0], pib, bt)
    return float(J)


def start_mean_myopic(n, nblocks, P1q, P2q, qprob):
    """Ponto inicial da subida (t, i): a miope com as tabelas medias sobre z."""
    P1m = (np.asarray(qprob)[:, None] * P1q).sum(0)
    P2m = (np.asarray(qprob)[:, None] * P2q).sum(0)
    return np.repeat((P2m > P1m).astype(float)[None, :], nblocks, axis=0)


def bayes_optimal_value_tables(n, T, P1q, P2q, qprob, G=30):
    """B* com os dois operadores informativos (3 valores ocultos): a crenca e' atualizada pelo resultado de QUALQUER tentativa. Mesma grade e interpolacao de pmsp/lo_bamdp."""
    qprob = np.asarray(qprob, float) / np.sum(qprob)
    assert P1q.shape[0] == 3 and P2q.shape[0] == 3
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
        posS, wS = BA.interp(bs, G, index)
        posF, wF = BA.interp(bf, G, index)
        return ps, posS, wS, posF, wF

    m1 = maps(np.asarray(P1q, float)[:, :n])
    m2 = maps(np.asarray(P2q, float)[:, :n])
    ii = np.arange(n)[:, None, None]
    V = np.repeat((100.0 * np.arange(n + 1) / n)[:, None], nb, axis=1)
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
    pos0, w0 = BA.interp(qprob[None, :], G, index)
    d0 = LX.initial_distribution(n)
    v0 = (d0[:, None] * V).sum(axis=0)
    return float((w0[0] * v0[pos0[0]]).sum())


# ------------------------------------------------------------------------------------------------ simuladores
@njit(cache=True)
def _init_idx(n, qprob):
    """Os mesmos sorteios de pmsp/lo_ctx._init, devolvendo o INDICE do valor oculto."""
    u = np.random.random()
    acc = 0.0
    qi = 0
    for z in range(qprob.shape[0]):
        acc += qprob[z]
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
def sim_explore_runs_gen(n, T, P1q, P2q, qprob, nrep, seed0):
    att2 = np.zeros((nrep, n + 1))
    suc2 = np.zeros((nrep, n + 1))
    att1 = np.zeros(n + 1)
    suc1 = np.zeros(n + 1)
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
                att1[i] += 1.0
                if y:
                    suc1[i] += 1.0
            else:
                att2[rep, i] += 1.0
                if y:
                    suc2[rep, i] += 1.0
            if y:
                i = _jump(i, n)
    return att2, suc2, att1, suc1


@njit(cache=True)
def sim_learner_gen(n, T, P1q, P2q, qprob, P1m, f, qa, logw, agent, nrep, seed0):
    """KG (agent 0) ou Bayes-miope (agent 2) com o modelo multiplicativo (P1m, f, qa, logw); a posteriori so' e' atualizada pelo RLS_2 (o modelo diz que o RLS_1 nao informa). Verdade generica."""
    final = np.zeros(nrep)
    a1 = np.zeros(nrep)
    nz = qa.shape[0]
    lw = np.zeros(nz)
    post = np.zeros(nz)
    pz = np.zeros(nz)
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
            p1 = P1m[i]
            mu2 = 0.0
            for z in range(nz):
                v = qa[z] * f[i]
                if v > 1.0:
                    v = 1.0
                pz[z] = v
                mu2 += post[z] * v
            a = 0
            if agent == 2:
                a = 1 if mu2 > p1 else 0
            else:
                m0 = p1 if p1 > mu2 else mu2
                ss = 0.0
                sf = 0.0
                for z in range(nz):
                    ss += post[z] * pz[z] * pz[z]
                    sf += post[z] * pz[z] * (1.0 - pz[z])
                mus = ss / mu2 if mu2 > 1e-15 else mu2
                muf = sf / (1.0 - mu2) if mu2 < 1.0 - 1e-15 else mu2
                nu = mu2 * (p1 if p1 > mus else mus) + (1.0 - mu2) * (p1 if p1 > muf else muf) - m0
                if nu < 0.0:
                    nu = 0.0
                H = T - t - 1
                a = 1 if mu2 + H * nu > p1 else 0
            if a == 0:
                pt = P1q[zt, i]
            else:
                pt = P2q[zt, i]
                n1 += 1.0
            u = np.random.random()
            y = u < pt
            if a == 1:
                for z in range(nz):
                    v = pz[z]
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


@njit(cache=True)
def sim_policy_bits_gen(n, T, P1q, P2q, qprob, Pqh, logw3, bits, lut, G, nrep, seed0):
    """A politica B* planejada no modelo ajustado (bits de pmsp/lo_matched.bayes_fit_policy), executada sob a verdade generica."""
    final = np.zeros(nrep)
    a1 = np.zeros(nrep)
    lw = np.zeros(3)
    b = np.zeros(3)
    for rep in range(nrep):
        np.random.seed(seed0 + rep)
        zt, i = _init_idx(n, qprob)
        for z in range(3):
            lw[z] = logw3[z]
        n1 = 0.0
        k = 0
        dirty = True
        for t in range(T):
            if i >= n:
                break
            if dirty:
                mx = max(lw[0], max(lw[1], lw[2]))
                s = 0.0
                for z in range(3):
                    b[z] = np.exp(lw[z] - mx)
                    s += b[z]
                for z in range(3):
                    b[z] /= s
                ra = b[0] * G
                rc = b[1] * G
                a0 = int(np.floor(ra + 0.5))
                c0 = int(np.floor(rc + 0.5))
                if a0 + c0 > G:
                    if ra - np.floor(ra) < rc - np.floor(rc):
                        a0 -= 1
                    else:
                        c0 -= 1
                if a0 < 0:
                    a0 = 0
                if c0 < 0:
                    c0 = 0
                k = lut[a0, c0]
                dirty = False
            byte = bits[t, i, k >> 3]
            a = (byte >> (7 - (k & 7))) & 1
            if a == 0:
                pt = P1q[zt, i]
            else:
                pt = P2q[zt, i]
                n1 += 1.0
            u = np.random.random()
            y = u < pt
            if a == 1:
                for z in range(3):
                    pz = Pqh[z, i]
                    if pz > 1.0 - 1e-12:
                        pz = 1.0 - 1e-12
                    if pz < 1e-12:
                        pz = 1e-12
                    if y:
                        lw[z] += np.log(pz)
                    else:
                        lw[z] += np.log(1.0 - pz)
                dirty = True
            if y:
                i = _jump(i, n)
        final[rep] = 100.0 * i / n
        a1[rep] = n1
    return final, a1
