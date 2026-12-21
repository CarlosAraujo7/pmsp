"""
pmsp/lo_horizon.py (Entrada 305, Ciclo 68: aprendizes conscientes do horizonte no laboratorio, item C3 da quarta revisao cega)
=============================================================================================================================
A quarta revisao cega (R4, 2026-12-16) pediu aprendizes mais fortes que Thompson e o Bayes-miope: o knowledge gradient (KG) e o
information-directed sampling (IDS). Os dois usam o MESMO modelo que os aprendizes da Entrada 303 (tabela P1m do RLS_1, perfil f(i)
do RLS_2, atomos qa do fator oculto com log-pesos logw; com o modelo verdadeiro: P1, P2, os tres q e a prior uniforme) e a mesma
posteriori exata sobre os atomos, atualizada so' pelas observacoes do RLS_2 (o RLS_1 nao informa sobre q):
  agent 0  KG online (Ryzhov, Powell e Frazier 2012): no nivel i, com mu2 = sum_z post_z p_z(i), p_z(i) = min(1, qa_z f(i)), e
           m0 = max(P1m(i), mu2), o ganho de informacao de uma observacao do RLS_2 e'
               nu = mu2 max(P1m(i), mu2_s) + (1 - mu2) max(P1m(i), mu2_f) - m0
           (mu2_s, mu2_f = media a posteriori depois de um sucesso / de uma falha). Joga o RLS_2 se mu2 + H nu > P1m(i), com
           H = T - t - 1 decisoes restantes. E' a regra classica do KG online: mede o valor da informacao pela melhora da decisao
           gulosa no nivel ATUAL, repetida no resto do horizonte (nao modela a mudanca de nivel).
  agent 1  IDS aleatorizado (Russo e Van Roy 2014/2018) sobre a acao otima no nivel atual, A*(q) = [p_q(i) > P1m(i)]:
           Delta_a = E[max(P1m(i), p_q(i))] - mu_a (arrependimento esperado de um passo), g2 = I(A*; Y) da observacao do RLS_2
           (g1 = 0). Minimiza (rho Delta2 + (1 - rho) Delta1)^2 / (rho g2) sobre rho em (0, 1]: rho* = 1 se Delta2 <= Delta1,
           senao min(1, Delta1 / (Delta2 - Delta1)); joga o RLS_2 com probabilidade rho*. Com g2 ~ 0 joga a acao gulosa.
  agent 2  Bayes-miope (validacao: identico repeticao a repeticao a pmsp/lo_matched.sim_myopic_model, que nao sorteia nada na selecao).
Pareamento: as sementes e os tres primeiros sorteios sao os do hospedeiro congelado (lo_ctx._init), de modo que a repeticao r tem o
mesmo q e o mesmo nivel inicial que em todas as Entradas 292-304.
"""
from __future__ import annotations

import numpy as np
from numba import njit

from . import lo_ctx as LC

AGENTS = {"kg": 0, "ids": 1, "myopic": 2}


@njit(cache=True)
def _h2(p):
    if p <= 1e-15 or p >= 1.0 - 1e-15:
        return 0.0
    return -p * np.log(p) - (1.0 - p) * np.log(1.0 - p)


@njit(cache=True)
def sim_horizon(n, T, P1, P2, qvals, qprob, P1m, f, qa, logw, agent, nrep, seed0):
    """nrep execucoes do aprendiz `agent` (0 KG, 1 IDS, 2 Bayes-miope) com o modelo (P1m, f, qa, logw). Devolve final[nrep] (pontos percentuais de n) e a1[nrep] (decisoes no RLS_2)."""
    final = np.zeros(nrep)
    a1 = np.zeros(nrep)
    nz = qa.shape[0]
    lw = np.zeros(nz)
    post = np.zeros(nz)
    pz = np.zeros(nz)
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
            elif agent == 0:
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
            else:
                emax = 0.0
                pa = 0.0
                sa = 0.0
                for z in range(nz):
                    if pz[z] > p1:
                        emax += post[z] * pz[z]
                        pa += post[z]
                        sa += post[z] * pz[z]
                    else:
                        emax += post[z] * p1
                d1 = emax - p1
                d2 = emax - mu2
                if d1 < 0.0:
                    d1 = 0.0
                if d2 < 0.0:
                    d2 = 0.0
                g2 = _h2(mu2)
                if pa > 1e-15:
                    g2 -= pa * _h2(sa / pa)
                if 1.0 - pa > 1e-15:
                    g2 -= (1.0 - pa) * _h2((mu2 - sa) / (1.0 - pa))
                if g2 <= 1e-12:
                    a = 1 if d2 < d1 else 0
                else:
                    if d2 <= d1:
                        rho = 1.0
                    else:
                        rho = d1 / (d2 - d1)
                        if rho > 1.0:
                            rho = 1.0
                    a = 1 if np.random.random() < rho else 0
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
                i = LC._jump(i, n)
        final[rep] = 100.0 * i / n
        a1[rep] = n1
    return final, a1
