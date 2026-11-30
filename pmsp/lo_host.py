"""
pmsp/lo_host.py (Entrada 292, Ciclo 57)
=======================================
LABORATORIO LEADINGONES: hospedeiro com VERDADE EXATA (pmsp/lo_exact.py) para testar as condicoes sob as quais um aprendiz online paga. Um hiper-heuristico escolhe, a cada iteracao, um entre K
operadores RLS_k (troca de k posicoes) sobre LeadingOnes; a aceitacao e' estrita. Como o processo e' uma cadeia de Markov no nivel i, o simulador usa a cadeia (distribuicao identica a de bits explicitos,
testada em tests/test_lo_exact_entrada292.py) e roda em numba.

Aprendizes e competidores (todos dentro do laco compilado; mesmas regras dos seletores de pmsp/de_host.py):
  0 FIXED(a)            braco fixo a = hp0                       5 GRG(tau = hp0)  (Lissovoi, Oliveto e Warwicker 2020; tau = 1 e' o Random Gradient)
  1 RAND                aleatorio uniforme                       6 QL(std)  alfa = hp0, piso de epsilon = hp1, gama 0,9, desempate pelo primeiro indice
  2 MIX(q = hp0)        mistura estacionaria (braco 0 com prob. q)  7 QL(rt)   idem, desempate aleatorio a cada decisao
  3 SCHED(a1, a2, s)    braco a1 = hp0 ate a iteracao s = hp2, depois a2 = hp1   8 UCB1(c = hp0), recompensa normalizada pelo maximo corrente
  4 ORACLE_INF          melhor braco no nivel atual conhecendo a qualidade oculta   9 PG(lr = hp0), por estado
 14 ORACLE_CLASS        melhor braco no nivel atual pela tabela media da classe   10 PM(alfa = hp0, pmin = hp1)
 11 AP(beta = hp0, alfa = hp1, pmin = hp2)   12 ETC(m = hp0)   13 SWUCB(W = hp0, c = hp1)
Estado de QL e PG: 3 faixas de progresso (i / n). Credito: 0 = alinhado (recompensa = tamanho da melhora; sucesso do GRG = melhora), 1 = proxy (recompensa = 1 se a jogada foi NAO-PIOR, isto e', melhora ou
neutra; sucesso do GRG = nao-pior), o analogo da taxa de sucesso do DE.
Heterogeneidade oculta: por execucao, uma qualidade q (de qvals, com probabilidades qprob) multiplica P(melhora) do braco 1.
Desempenho: nivel final em pontos percentuais de n.
"""
from __future__ import annotations

import numpy as np
from numba import njit

NMAXK = 4
NAMES = {"fixed": 0, "rand": 1, "mix": 2, "sched": 3, "oracle_inf": 4, "grg": 5, "ql_std": 6, "ql_rt": 7, "ucb": 8, "pg": 9, "pm": 10, "ap": 11, "etc": 12, "swucb": 13, "oracle_class": 14}


@njit(cache=True)
def _argmax_first(v, K):
    b = 0
    for a in range(1, K):
        if v[a] > v[b]:
            b = a
    return b


@njit(cache=True)
def _jump_level(i, n):
    """Novo nivel apos uma melhora: i + 1 + G, G geometrico (P(G >= g) = 2^-g), truncado em n."""
    u = np.random.random()
    if u <= 0.0:
        u = 1e-300
    g = int(np.floor(-np.log2(u)))
    j = i + 1 + g
    if j > n:
        j = n
    return j


@njit(cache=True)
def sim_runs(n, T, K, Pimp, Pnw, Pclass, qvals, qprob, agent, hp, credit, nrep, seed0):
    """nrep execucoes independentes. Devolve final[nrep] (nivel final), succ[nrep] (melhoras), a1lo/nlo/a1hi/nhi[nrep] (decisoes no braco 1 e totais, abaixo e acima de n/2)."""
    final = np.zeros(nrep)
    succ = np.zeros(nrep)
    a1lo = np.zeros(nrep)
    nlo = np.zeros(nrep)
    a1hi = np.zeros(nrep)
    nhi = np.zeros(nrep)
    nq = qvals.shape[0]
    half = n // 2
    for rep in range(nrep):
        np.random.seed(seed0 + rep)
        # qualidade oculta desta execucao
        qi = 0
        if nq > 1:
            u = np.random.random()
            acc = 0.0
            for z in range(nq):
                acc += qprob[z]
                if u <= acc:
                    qi = z
                    break
                qi = z
        qm = qvals[qi]
        pimp = Pimp.copy()
        pnw = Pnw.copy()
        if qm != 1.0 and K > 1:
            for i in range(n + 1):
                neu = pnw[1, i] - pimp[1, i]
                v = pimp[1, i] * qm
                if v > 1.0:
                    v = 1.0
                pimp[1, i] = v
                w = v + neu
                if w > 1.0:
                    w = 1.0
                pnw[1, i] = w
        # nivel inicial
        i = n
        u = np.random.random()
        if u <= 0.0:
            u = 1e-300
        g = int(np.floor(-np.log2(u)))
        i = g if g < n else n
        # estado dos aprendizes
        Q = np.zeros((3, NMAXK))
        eps = 1.0
        cnt = np.zeros(NMAXK)
        rs = np.zeros(NMAXK)
        rmax = 0.0
        tsel = 0
        H = np.zeros((3, NMAXK))
        rbar = 0.0
        nupd = 0
        pi_last = np.zeros(NMAXK)
        pmq = np.ones(NMAXK)
        apq = np.ones(NMAXK)
        app = np.zeros(NMAXK)
        for a in range(K):
            app[a] = 1.0 / K
        commit = -1
        cur = np.random.randint(0, K)
        ct = 0
        W = 1
        if agent == 13:
            W = int(hp[0])
            if W < 1:
                W = 1
        bufa = np.zeros(W, dtype=np.int64)
        bufr = np.zeros(W)
        head = 0
        filled = 0
        nW = np.zeros(NMAXK)
        sW = np.zeros(NMAXK)
        nsucc = 0
        s_a1lo = 0.0
        s_nlo = 0.0
        s_a1hi = 0.0
        s_nhi = 0.0
        for t in range(T):
            s = (3 * i) // n
            if s > 2:
                s = 2
            # ------------------------------------------------------------ selecao
            a = 0
            if agent == 0:
                a = int(hp[0])
            elif agent == 1:
                a = np.random.randint(0, K)
            elif agent == 2:
                a = 0 if np.random.random() < hp[0] else 1
            elif agent == 3:
                a = int(hp[0]) if t < int(hp[2]) else int(hp[1])
            elif agent == 4:
                a = _argmax_first(pimp[:, i], K)
            elif agent == 14:
                a = _argmax_first(Pclass[:, i], K)
            elif agent == 5:
                if ct >= int(hp[0]):
                    cur = np.random.randint(0, K)
                    ct = 0
                a = cur
            elif agent == 6 or agent == 7:
                if np.random.random() < eps:
                    a = np.random.randint(0, K)
                else:
                    mx = Q[s, 0]
                    for z in range(1, K):
                        if Q[s, z] > mx:
                            mx = Q[s, z]
                    if agent == 6:
                        a = 0
                        for z in range(K):
                            if Q[s, z] == mx:
                                a = z
                                break
                    else:
                        nt = 0
                        for z in range(K):
                            if Q[s, z] == mx:
                                nt += 1
                        pick = np.random.randint(0, nt)
                        c2 = 0
                        a = 0
                        for z in range(K):
                            if Q[s, z] == mx:
                                if c2 == pick:
                                    a = z
                                    break
                                c2 += 1
                eps = eps * 0.995
                if eps < hp[1]:
                    eps = hp[1]
            elif agent == 8:
                tsel += 1
                a = -1
                for z in range(K):
                    if cnt[z] == 0:
                        a = z
                        break
                if a < 0:
                    best = -1e300
                    for z in range(K):
                        v = rs[z] / cnt[z] + hp[0] * np.sqrt(np.log(tsel) / cnt[z])
                        if v > best:
                            best = v
                            a = z
            elif agent == 9:
                mxh = H[s, 0]
                for z in range(1, K):
                    if H[s, z] > mxh:
                        mxh = H[s, z]
                tot = 0.0
                for z in range(K):
                    pi_last[z] = np.exp(H[s, z] - mxh)
                    tot += pi_last[z]
                u = np.random.random() * tot
                acc = 0.0
                a = K - 1
                for z in range(K):
                    acc += pi_last[z]
                    if u <= acc:
                        a = z
                        break
                for z in range(K):
                    pi_last[z] = pi_last[z] / tot
            elif agent == 10:
                sq = 0.0
                for z in range(K):
                    sq += pmq[z]
                pm_min = hp[1]
                u = np.random.random()
                acc = 0.0
                a = K - 1
                for z in range(K):
                    acc += pm_min + (1.0 - K * pm_min) * pmq[z] / sq
                    if u <= acc:
                        a = z
                        break
            elif agent == 11:
                sp = 0.0
                for z in range(K):
                    sp += app[z]
                u = np.random.random() * sp
                acc = 0.0
                a = K - 1
                for z in range(K):
                    acc += app[z]
                    if u <= acc:
                        a = z
                        break
            elif agent == 12:
                if commit >= 0:
                    a = commit
                else:
                    a = 0
                    for z in range(1, K):
                        if cnt[z] < cnt[a]:
                            a = z
            elif agent == 13:
                tsel += 1
                a = -1
                for z in range(K):
                    if nW[z] == 0:
                        a = z
                        break
                if a < 0:
                    best = -1e300
                    lw = np.log(float(tsel if tsel < W else W))
                    if lw < 0.0:
                        lw = 0.0
                    for z in range(K):
                        rm = rmax if rmax > 0.0 else 1.0
                        v = (sW[z] / nW[z]) / rm + hp[1] * np.sqrt(lw / nW[z])
                        if v > best:
                            best = v
                            a = z
            # ------------------------------------------------------------ ambiente
            imp = False
            nonworse = False
            i2 = i
            if i < n:
                u = np.random.random()
                if u < pimp[a, i]:
                    imp = True
                    nonworse = True
                    i2 = _jump_level(i, n)
                elif u < pnw[a, i]:
                    nonworse = True
            if imp:
                nsucc += 1
            if i < half:
                s_nlo += 1.0
                if a == 1:
                    s_a1lo += 1.0
            else:
                s_nhi += 1.0
                if a == 1:
                    s_a1hi += 1.0
            if credit == 0:
                r = float(i2 - i)
                good = imp
            else:
                r = 1.0 if nonworse else 0.0
                good = nonworse
            s2 = (3 * i2) // n
            if s2 > 2:
                s2 = 2
            # ------------------------------------------------------------ atualizacao
            if agent == 5:
                if good:
                    ct = 0
                else:
                    ct += 1
            elif agent == 6 or agent == 7:
                mq = Q[s2, 0]
                for z in range(1, K):
                    if Q[s2, z] > mq:
                        mq = Q[s2, z]
                Q[s, a] += hp[0] * (r + 0.9 * mq - Q[s, a])
            elif agent == 8:
                if r > rmax:
                    rmax = r
                cnt[a] += 1.0
                rs[a] += (r / rmax) if rmax > 0.0 else 0.0
            elif agent == 9:
                if r > rmax:
                    rmax = r
                rn = (r / rmax) if rmax > 0.0 else 0.0
                for z in range(K):
                    ind = 1.0 if z == a else 0.0
                    H[s, z] += hp[0] * (rn - rbar) * (ind - pi_last[z])
                nupd += 1
                rbar += (rn - rbar) / nupd
            elif agent == 10:
                pmq[a] = (1.0 - hp[0]) * pmq[a] + hp[0] * r
            elif agent == 11:
                apq[a] = (1.0 - hp[1]) * apq[a] + hp[1] * r
                ab = _argmax_first(apq, K)
                pmax = 1.0 - (K - 1) * hp[2]
                for z in range(K):
                    tgt = pmax if z == ab else hp[2]
                    app[z] += hp[0] * (tgt - app[z])
            elif agent == 12:
                cnt[a] += 1.0
                rs[a] += r
                if commit < 0:
                    allm = True
                    for z in range(K):
                        if cnt[z] < hp[0]:
                            allm = False
                    if allm:
                        bm = -1e300
                        for z in range(K):
                            v = rs[z] / cnt[z]
                            if v > bm:
                                bm = v
                                commit = z
            elif agent == 13:
                if r > rmax:
                    rmax = r
                if filled == W:
                    oa = bufa[head]
                    nW[oa] -= 1.0
                    sW[oa] -= bufr[head]
                else:
                    filled += 1
                bufa[head] = a
                bufr[head] = r
                head += 1
                if head == W:
                    head = 0
                nW[a] += 1.0
                sW[a] += r
            i = i2
        final[rep] = 100.0 * i / n
        succ[rep] = nsucc
        a1lo[rep] = s_a1lo
        nlo[rep] = s_nlo
        a1hi[rep] = s_a1hi
        nhi[rep] = s_nhi
    return final, succ, a1lo, nlo, a1hi, nhi
