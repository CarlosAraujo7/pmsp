"""
pmsp/lo_bayes.py (Entrada 295, Ciclo 60)
========================================
O APRENDIZ COM ESTRUTURA no laboratorio LeadingOnes com qualidade oculta (pmsp/lo_host.py e lo_exact.py, congelados): um aprendiz bayesiano que conhece o PROCESSO (as tabelas P(melhora) dos dois operadores em
funcao do nivel, que ele observa, e que a qualidade oculta q multiplica P(melhora) do RLS_2) e uma crenca previa sobre q, mas NAO o q da execucao. Ele mantem a posteriori sobre uma grade de valores de q (pelas
observacoes de melhora/nao-melhora quando usa o RLS_2; o RLS_1 nao informa sobre q) e escolhe o operador:
  fixed     braco fixo `arm` (validacao do pareamento com o hospedeiro congelado)
  oracle    o oraculo informado (conhece q): RLS_2 se min(1, q P2(i)) > P1(i) (validacao; identico a pmsp/lo_host agent 4)
  myopic    Bayes-miope: RLS_2 se a P(melhora) esperada a posteriori do RLS_2 for maior que P1(i)
  thompson  amostra q da posteriori a cada decisao e age como o oraculo para o q amostrado
  probe     usa o RLS_2 nas primeiras `probe` decisoes e depois o Bayes-miope
Pareamento: a semente de cada repeticao e a ordem dos sorteios iniciais sao as do hospedeiro congelado (semente seed0 + rep; q; nivel inicial; um randint de inicializacao), de modo que a repeticao r tem o mesmo q e o
mesmo nivel inicial que a repeticao r de todos os metodos gravados em results/entrada292*_lo_runs_*.npz (que usam seed0 = 5.000.000): as diferencas sao PAREADAS. Para os bracos fixos e o oraculo (sem sorteios na selecao)
o resultado e' IDENTICO ao do hospedeiro congelado repeticao a repeticao (tests/test_lo_bayes_entrada295.py).
Priors (a grade `qgrid` e o log da previa `logprior` sao argumentos): ideal = os tres valores verdadeiros, equiprovaveis; mal especificada = (0,6; 0,3; 0,1) sobre os mesmos tres valores; grade fina = 41 valores
log-uniformes em [0,1; 10] (o suporte NAO contem os valores verdadeiros: 0,316 e 3,16 em vez de 0,3 e 3).
"""
from __future__ import annotations

import numpy as np
from numba import njit

AGENTS = {"fixed": 0, "oracle": 1, "myopic": 2, "thompson": 3, "probe": 4}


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
def sim_bayes(n, T, P1, P2, qvals, qprob, qgrid, logprior, agent, arm, probe, nrep, seed0):
    """nrep execucoes. Devolve final[nrep] (nivel final, pontos percentuais de n), a1[nrep] (decisoes no RLS_2), succ[nrep] (melhoras) e ptrue[nrep] (massa final da posteriori no ponto da grade mais proximo do q verdadeiro)."""
    final = np.zeros(nrep)
    a1 = np.zeros(nrep)
    succ = np.zeros(nrep)
    ptrue = np.zeros(nrep)
    nq = qvals.shape[0]
    nz = qgrid.shape[0]
    lw = np.zeros(nz)
    post = np.zeros(nz)
    for rep in range(nrep):
        np.random.seed(seed0 + rep)
        u = np.random.random()
        acc = 0.0
        qi = 0
        for z in range(nq):
            acc += qprob[z]
            if u <= acc:
                qi = z
                break
            qi = z
        qm = qvals[qi]
        u = np.random.random()
        if u <= 0.0:
            u = 1e-300
        g = int(np.floor(-np.log2(u)))
        i = g if g < n else n
        np.random.randint(0, 2)                       # reproduz o sorteio de inicializacao do hospedeiro congelado (cur = randint(0, K), K = 2)
        for z in range(nz):
            lw[z] = logprior[z]
        dirty = True
        nstar = 0
        bd = 1e300
        for z in range(nz):
            d = abs(np.log(qgrid[z]) - np.log(qm))
            if d < bd:
                bd = d
                nstar = z
        n1 = 0.0
        ns = 0.0
        for t in range(T):
            if i >= n:
                break
            p1 = P1[i]
            p2 = P2[i]
            a = 0
            if agent == 0:
                a = arm
            elif agent == 1:
                v = qm * p2
                if v > 1.0:
                    v = 1.0
                a = 1 if v > p1 else 0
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
                if agent == 3:
                    uu = np.random.random()
                    cum = 0.0
                    zq = nz - 1
                    for z in range(nz):
                        cum += post[z]
                        if uu <= cum:
                            zq = z
                            break
                    v = qgrid[zq] * p2
                    if v > 1.0:
                        v = 1.0
                    a = 1 if v > p1 else 0
                else:
                    ev = 0.0
                    for z in range(nz):
                        v = qgrid[z] * p2
                        if v > 1.0:
                            v = 1.0
                        ev += post[z] * v
                    a = 1 if ev > p1 else 0
                    if agent == 4 and t < probe:
                        a = 1
            if a == 0:
                pt = p1
            else:
                pt = qm * p2
                if pt > 1.0:
                    pt = 1.0
                n1 += 1.0
            u = np.random.random()
            y = u < pt
            if y:
                ns += 1.0
            if a == 1 and agent >= 2:
                for z in range(nz):
                    pz = qgrid[z] * p2
                    if pz > 1.0:
                        pz = 1.0
                    if pz < 1e-12:
                        pz = 1e-12
                    if pz > 1.0 - 1e-12:
                        pz = 1.0 - 1e-12
                    if y:
                        lw[z] += np.log(pz)
                    else:
                        lw[z] += np.log(1.0 - pz)
                dirty = True
            if y:
                i = _jump(i, n)
        final[rep] = 100.0 * i / n
        a1[rep] = n1
        succ[rep] = ns
        if agent >= 2:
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
            ptrue[rep] = post[nstar]
    return final, a1, succ, ptrue


def priors(name, qvals, qprob):
    """(qgrid, logprior) do aprendiz para o nome da previa."""
    qv = np.asarray(qvals, float)
    if name == "ideal":
        return qv.copy(), np.log(np.asarray(qprob, float))
    if name == "misspec":
        w = np.array([0.6, 0.3, 0.1])
        return qv.copy(), np.log(w)
    if name == "fine":
        g = np.exp(np.linspace(np.log(0.1), np.log(10.0), 41))
        return g, np.full(41, -np.log(41.0))
    raise ValueError(name)
