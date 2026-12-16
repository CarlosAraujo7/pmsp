"""
pmsp/lo_matched.py (Entrada 303, Ciclo 66: a perda do aprendiz online e' da PRIOR ou de aprender online?)
=========================================================================================================
A quarta revisao cega (2026-12-16, consenso 4/4) notou que, na Entrada 302, o aprendiz online com tabelas aprendidas (`ratio_ts`, pmsp/lo_ctx.py) usa uma prior PLANA sobre o fator (41 pontos em [0,1; 10]) e
tabelas medias sobre q, enquanto a politica offline (t, i) por dados usa o modelo ajustado (tabela do RLS_1, f(i) e uma prior empirica de 5 atomos). A diferenca entre os dois mistura prior/modelo e momento do
aprendizado. Aqui os aprendizes online recebem o MESMO modelo ajustado que a politica offline:
  sim_myopic_model   Bayes-miope com o modelo ajustado: posteriori sobre os atomos qa (pesos w) pelas observacoes do RLS_2 sob p_z(i) = min(1, qa_z f(i)); joga o RLS_2 se sum_z post_z p_z(i) > P1m(i).
                     (O Thompson com o modelo ajustado e' lo_ctx.sim_ctx com agent 3, rgrid = qa, logprior = log w, P1m, P2m = f: o mesmo codigo do ratio_ts, so' a prior e as tabelas mudam.)
  bayes_fit_policy   a politica de Bayes otima sob o modelo AJUSTADO com 3 atomos (os tercis de log q_r; a DP de pmsp/lo_bamdp.py so' tem a grade de 3 atomos): a mesma passagem regressiva do B* da Entrada 300
                     (grade do simplex G = 30, interpolacao linear), guardando a acao otima em cada (t, i, ponto da grade) em bits.
  sim_policy_bits    simula essa politica sob o modelo VERDADEIRO nas repeticoes pareadas: o aprendiz atualiza a crenca EXATA sobre os 3 atomos pelo modelo ajustado e joga a acao do ponto da grade mais proximo.
                     (Uma avaliacao cruzada por DP com interpolacao foi testada e descartada antes de qualquer bateria: com G = 30 o vies de interpolacao era de 0,45 ponto em n = 30, maior que os efeitos medidos.)
                     Com o modelo verdadeiro, a simulacao estima o valor do B* arredondado na grade (validacao: perto do B* exato).
Pareamento: as sementes e os tres primeiros sorteios sao os do hospedeiro congelado (lo_ctx._init), de modo que a repeticao r tem o mesmo q e o mesmo nivel inicial que em todas as Entradas 292-302.
"""
from __future__ import annotations

import numpy as np
from numba import njit

from . import lo_bamdp as BA
from . import lo_ctx as LC
from . import lo_exact as LX


@njit(cache=True)
def sim_myopic_model(n, T, P1, P2, qvals, qprob, P1m, f, qa, logw, nrep, seed0):
    """nrep execucoes do Bayes-miope com o modelo ajustado (P1m, f, atomos qa, log-pesos logw). Devolve final[nrep] (pontos percentuais de n) e a1[nrep] (decisoes no RLS_2)."""
    final = np.zeros(nrep)
    a1 = np.zeros(nrep)
    nz = qa.shape[0]
    lw = np.zeros(nz)
    post = np.zeros(nz)
    for rep in range(nrep):
        np.random.seed(seed0 + rep)
        qm, i = LC._init(n, qvals, qprob)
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
            v = 0.0
            for z in range(nz):
                pz = qa[z] * f[i]
                if pz > 1.0:
                    pz = 1.0
                v += post[z] * pz
            a = 1 if v > P1m[i] else 0
            if a == 0:
                pt = P1[i]
            else:
                pt = qm * P2[i]
                if pt > 1.0:
                    pt = 1.0
                n1 += 1.0
            u = np.random.random()
            y = u < pt
            if a == 1:
                for z in range(nz):
                    pz = qa[z] * f[i]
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
                i = LC._jump(i, n)
        final[rep] = 100.0 * i / n
        a1[rep] = n1
    return final, a1


def _posterior_maps(grid, Pq, G, index):
    """Para cada (nivel, ponto da grade): P(melhora do RLS_2) sob a crenca e as posicoes/pesos de interpolacao das crencas apos sucesso e falha. Pq [3, n] (niveis 0..n-1)."""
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


def bayes_fit_policy(n, T, P1m, f, qa3, w3, G=30):
    """Politica de Bayes otima sob o modelo ajustado (P1m, f, 3 atomos qa3, prior w3): (valor sob o modelo ajustado, bits [T, n, ceil(nb/8)] da acao otima, 1 = RLS_2, ordem de np.packbits)."""
    qa3 = np.asarray(qa3, float)
    w3 = np.asarray(w3, float) / np.sum(w3)
    assert len(qa3) == 3
    grid, index = BA.belief_grid(G)
    nb = grid.shape[0]
    P1h = np.asarray(P1m, float)[:n]
    Pqh = np.minimum(1.0, qa3[:, None] * np.asarray(f, float)[None, :n])          # [3, n]
    ps, posS, wS, posF, wF = _posterior_maps(grid, Pqh, G, index)
    ii = np.arange(n)[:, None, None]
    V = np.repeat((100.0 * np.arange(n + 1) / n)[:, None], nb, axis=1)
    bits = np.zeros((T, n, (nb + 7) // 8), np.uint8)
    for t in range(T - 1, -1, -1):
        W = BA.kernel_axis0(V, n)
        V0 = V[:n] + P1h[:, None] * (W[:n] - V[:n])
        succ = (wS * W[:n][ii, posS]).sum(axis=2)
        fail = (wF * V[:n][ii, posF]).sum(axis=2)
        V1 = ps * succ + (1.0 - ps) * fail
        act = V1 > V0
        bits[t] = np.packbits(act, axis=1)
        newV = np.empty_like(V)
        newV[:n] = np.where(act, V1, V0)
        newV[n] = 100.0
        V = newV
    pos0, w0 = BA.interp(w3[None, :], G, index)
    d0 = LX.initial_distribution(n)
    v0 = (d0[:, None] * V).sum(axis=0)
    return float((w0[0] * v0[pos0[0]]).sum()), bits


def grid_lut(G):
    """lut[a, c] = posicao do ponto (a, c, G - a - c) da grade do simplex (a + c <= G)."""
    _, index = BA.belief_grid(G)
    lut = np.full((G + 1, G + 1), -1, np.int64)
    for (a, c), k in index.items():
        lut[a, c] = k
    return lut


@njit(cache=True)
def sim_policy_bits(n, T, P1, P2, qvals, qprob, Pqh, logw3, bits, lut, G, nrep, seed0):
    """nrep execucoes da politica guardada em bits (Pqh [3, n+1] o modelo ajustado do RLS_2; crenca exata sobre os 3 atomos; acao do ponto da grade mais proximo). Devolve final[nrep] e a1[nrep]."""
    final = np.zeros(nrep)
    a1 = np.zeros(nrep)
    lw = np.zeros(3)
    b = np.zeros(3)
    for rep in range(nrep):
        np.random.seed(seed0 + rep)
        qm, i = LC._init(n, qvals, qprob)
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
                # nearest grid point: round the first two coordinates, keep a + c <= G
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
                pt = P1[i]
            else:
                pt = qm * P2[i]
                if pt > 1.0:
                    pt = 1.0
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
                i = LC._jump(i, n)
        final[rep] = 100.0 * i / n
        a1[rep] = n1
    return final, a1


def upsample(pib, T, nblocks_new):
    """Politica em blocos [B, n+1] -> [B', n+1]: cada bloco novo herda o valor do bloco antigo do seu primeiro instante (com T divisivel por B' e B' multiplo de B a politica no tempo e' identica)."""
    from . import lo_ti as TI
    old = TI.block_of(T, pib.shape[0])
    new = TI.block_of(T, nblocks_new)
    first = np.array([np.nonzero(new == j)[0][0] for j in range(nblocks_new)])
    return pib[old[first]].copy()
