"""
pmsp/lo_ctx.py (Entrada 300, Ciclo 63: laboratorio 2, a escada de informacao)
============================================================================
Tres APRENDIZES NOVOS no laboratorio LeadingOnes com qualidade oculta, pedidos pela terceira revisao cega: aprendizes que veem as MESMAS observacoes do aprendiz bayesiano (nivel, operador, melhora ou nao) mas NAO
recebem a estrutura do processo de presente.
  agent 0  fixed      braco fixo `arm` (validacao: deve reproduzir o RLS_1/RLS_2 fixo do hospedeiro congelado repeticao a repeticao)
  agent 1  ctx_ts     Thompson contextual GENERICO: uma Beta(alpha0, beta0) por (operador, faixa de nivel), faixas iguais de nivel (`nbins`), sem modelo do processo; a cada decisao sorteia a P(melhora) de cada
                      operador na faixa atual e joga o maior. Com alpha0 = beta0 = 1 nao sabe nada (aprendiz generico com a mesma informacao).
  agent 2  ctx_eb     o mesmo, com a previa por (operador, faixa) APRENDIDA OFFLINE (Bayes empirico: media das execucoes de afinacao vezes uma forca s escolhida na validacao). Aprende a estrutura offline e adapta online.
  agent 3  ratio_ts   Thompson com ESTRUTURA APRENDIDA: as tabelas P1m(i), P2m(i) sao estimadas offline (execucoes de afinacao com operador ao acaso, media sobre q) e o aprendiz supoe P(melhora do RLS_2) = min(1,
                      r P2m(i)) com o fator r desconhecido, posteriori numa grade log-uniforme de 41 pontos em [0,1; 10] (a mesma da previa 'fine' da Entrada 295, cujo suporte nao contem os valores verdadeiros).
                      E' o aprendiz da Entrada 295 sem as tabelas verdadeiras: a estrutura multiplicativa e' suposta, as tabelas sao aprendidas.
Pareamento: a semente de cada repeticao e os tres primeiros sorteios (q, nivel inicial, um randint) sao os do hospedeiro congelado (pmsp/lo_host.py, pmsp/lo_bayes.py), de modo que a repeticao r tem o mesmo q e o mesmo
nivel inicial em todos os metodos (seed0 = 5.000.000 nas execucoes de teste). As afinacoes usam sementes disjuntas (Entrada 300: 300.000.000 e 301.000.000).
"""
from __future__ import annotations

import numpy as np
from numba import njit

AGENTS = {"fixed": 0, "ctx_ts": 1, "ctx_eb": 2, "ratio_ts": 3}


@njit(cache=True)
def _init(n, qvals, qprob):
    u = np.random.random()
    acc = 0.0
    qi = 0
    for z in range(qvals.shape[0]):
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
    return qvals[qi], i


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
def sim_ctx(n, T, P1, P2, qvals, qprob, agent, arm, nbins, alpha0, beta0, P1m, P2m, rgrid, logprior, nrep, seed0):
    """nrep execucoes. alpha0/beta0 [2, nbins] (ctx_ts, ctx_eb); P1m/P2m [n+1] e rgrid/logprior (ratio_ts). Devolve final[nrep] (pontos percentuais de n) e a1[nrep] (decisoes no RLS_2)."""
    final = np.zeros(nrep)
    a1 = np.zeros(nrep)
    nz = rgrid.shape[0]
    al = np.zeros((2, nbins))
    be = np.zeros((2, nbins))
    lw = np.zeros(nz)
    post = np.zeros(nz)
    for rep in range(nrep):
        np.random.seed(seed0 + rep)
        qm, i = _init(n, qvals, qprob)
        for a in range(2):
            for b in range(nbins):
                al[a, b] = alpha0[a, b]
                be[a, b] = beta0[a, b]
        for z in range(nz):
            lw[z] = logprior[z]
        dirty = True
        n1 = 0.0
        for t in range(T):
            if i >= n:
                break
            b = (i * nbins) // n
            if b >= nbins:
                b = nbins - 1
            a = 0
            if agent == 0:
                a = arm
            elif agent == 1 or agent == 2:
                th0 = np.random.beta(al[0, b], be[0, b])
                th1 = np.random.beta(al[1, b], be[1, b])
                a = 1 if th1 > th0 else 0
            else:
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
                uu = np.random.random()
                cum = 0.0
                zq = nz - 1
                for z in range(nz):
                    cum += post[z]
                    if uu <= cum:
                        zq = z
                        break
                v = rgrid[zq] * P2m[i]
                if v > 1.0:
                    v = 1.0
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
            if agent == 1 or agent == 2:
                if y:
                    al[a, b] += 1.0
                else:
                    be[a, b] += 1.0
            elif agent == 3 and a == 1:
                for z in range(nz):
                    pz = rgrid[z] * P2m[i]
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


@njit(cache=True)
def sim_explore(n, T, P1, P2, qvals, qprob, nrep, seed0):
    """Execucoes de AFINACAO com o operador sorteado ao acaso a cada decisao: contagens por nivel de tentativas e melhoras de cada operador (att[2, n+1], suc[2, n+1])."""
    att = np.zeros((2, n + 1))
    suc = np.zeros((2, n + 1))
    for rep in range(nrep):
        np.random.seed(seed0 + rep)
        qm, i = _init(n, qvals, qprob)
        for t in range(T):
            if i >= n:
                break
            a = 1 if np.random.random() < 0.5 else 0
            if a == 0:
                pt = P1[i]
            else:
                pt = qm * P2[i]
                if pt > 1.0:
                    pt = 1.0
            y = np.random.random() < pt
            att[a, i] += 1.0
            if y:
                suc[a, i] += 1.0
                i = _jump(i, n)
    return att, suc


def smooth_tables(att, suc, min_att=200):
    """Tabela por nivel: para cada nivel, a janela simetrica de niveis e' alargada ate' somar >= min_att tentativas (ou cobrir tudo); a estimativa e' (melhoras + 0,5) / (tentativas + 1). Devolve [2, n+1]."""
    K, m = att.shape
    out = np.zeros((K, m))
    for a in range(K):
        for i in range(m):
            h = 0
            while True:
                lo, hi = max(0, i - h), min(m, i + h + 1)
                A = att[a, lo:hi].sum()
                if A >= min_att or (lo == 0 and hi == m):
                    break
                h += 1
            out[a, i] = (suc[a, lo:hi].sum() + 0.5) / (A + 1.0)
    return out


def bin_means(att, suc, n, nbins):
    """Media de melhora por (operador, faixa de nivel) nas execucoes de afinacao: [2, nbins] (faixas sem dados recebem 0,5)."""
    out = np.full((2, nbins), 0.5)
    b = np.minimum((np.arange(n + 1) * nbins) // n, nbins - 1)
    for a in range(2):
        for k in range(nbins):
            sel = (b == k)
            sel[n] = False
            A = att[a, sel].sum()
            if A > 0:
                out[a, k] = (suc[a, sel].sum() + 0.5) / (A + 1.0)
    return out


def ratio_grid():
    g = np.exp(np.linspace(np.log(0.1), np.log(10.0), 41))
    return g, np.full(41, -np.log(41.0))
