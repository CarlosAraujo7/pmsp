"""
pmsp/lo_block.py (Entrada 324, passo B da nona revisao): aprendizes do laboratorio que valorizam BLOCOS de observacoes, e o GRG.
================================================================================================================================
O KG (pmsp/lo_horizon, agente 0) mede o valor de UMA observacao do RLS_2. Uma falha quase nao muda a posteriori, e o valor marginal da informacao nao e' concavo
(Frazier e Powell 2010): uma observacao pode valer zero quando m observacoes valem muito. Aqui, quando a media a posteriori mu2 do RLS_2 fica abaixo de P1:
  mode 0 (BKG)   joga o RLS_2 se, para algum m em {1, 2, 4, ...} (m <= min(H, 8n), H = T - t),
                     (H - m) * ( E_k[max(P1(i), mu2^{k,m}(i))] - P1(i) ) > m * (P1(i) - mu2(i)),
                 com k ~ sucessos em m tentativas no nível atual i (como no KG, o nivel e' tratado como fixo);
  mode 1 (BTKG)  o ganho e' somado nos niveis que a execucao ainda vai atravessar (faixas e duracoes de pmsp/lo_tkg, com M faixas), em vez de repetido no nivel atual.
Se mu2 > P1 joga o RLS_2, como o KG. A decisao "RLS_1" so' e' refeita quando o nivel muda: o RLS_1 nao informa sobre q e o valor so' cai com H.
  GRG            generalised random gradient (Lissovoi, Oliveto e Warwicker): sorteia um operador e o mantem enquanto ele melhora ao menos uma vez a cada tau iteracoes. Sem modelo.
Sorteio de q e do nivel inicial identicos aos de lo_ctx._init. Todos devolvem final[nrep] (pontos de n), n2[nrep] (decisoes no RLS_2) e q[nrep].
"""
from __future__ import annotations

import numpy as np
from numba import njit

from . import lo_ctx as LC


@njit(cache=True)
def _post(lw, post):
    mx = lw.max()
    s = 0.0
    for z in range(lw.shape[0]):
        post[z] = np.exp(lw[z] - mx)
        s += post[z]
    for z in range(lw.shape[0]):
        post[z] /= s


@njit(cache=True)
def explore(mode, i, n, H, P1, f, qa, post, pz, mu2, M, tau, lev, term):
    """vale a pena um bloco do RLS_2 agora? (chamada so' com mu2 <= P1[i])"""
    nz = qa.shape[0]
    p1 = P1[i]
    d = p1 - mu2
    nb = 0
    if mode == 1:                                            # faixas futuras sob a politica gulosa atual
        width = (n - i) / M
        left = float(H)
        for j in range(M):
            l = i + int(j * width)
            if l >= n:
                break
            m = 0.0
            for z in range(nz):
                m += post[z] * min(1.0, qa[z] * f[l])
            r = max(P1[l], m)
            tau[j] = min(width / (2.0 * r), left)
            lev[j] = l
            nb += 1
            left -= tau[j]
            if left <= 0.0:
                break
    else:
        tau[0] = float(H); lev[0] = i; nb = 1
    m = 1
    cap = min(H, 8 * n)
    while m <= cap:
        for z in range(nz):
            term[z] = post[z] * (1.0 - pz[z]) ** m
        mean = m * pz.max()
        K = min(m, int(mean + 8.0 * np.sqrt(mean) + 10.0))
        gain = 0.0
        skip = float(m)                                      # o bloco consome os primeiros m passos
        for j in range(nb):
            base = 0.0
            for z in range(nz):
                base += post[z] * min(1.0, qa[z] * f[lev[j]])
            tau_j = tau[j]
            if skip >= tau_j:
                skip -= tau_j
                continue
            tau_j -= skip
            skip = 0.0
            pl = P1[lev[j]]
            ev = 0.0
            mass = 0.0
            for z in range(nz):
                term[z] = post[z] * (1.0 - pz[z]) ** m
            for k in range(K + 1):
                w = 0.0
                s = 0.0
                for z in range(nz):
                    w += term[z]
                    s += term[z] * min(1.0, qa[z] * f[lev[j]])
                    term[z] *= (m - k) / (k + 1.0) * pz[z] / (1.0 - pz[z])
                ev += max(pl * w, s)
                mass += w
            gain += tau_j * (ev - mass * max(pl, base))
        if gain > m * d:
            return True
        m *= 2
    return False


@njit(cache=True)
def sim_block(mode, n, T, P1, P2, qvals, qprob, M, nrep, seed0):
    """BKG (mode 0) ou BTKG (mode 1) com o processo e a prior verdadeiros."""
    final, n2, qs = np.zeros(nrep), np.zeros(nrep), np.zeros(nrep)
    nz = qvals.shape[0]
    lw, post, pz, term = np.zeros(nz), np.zeros(nz), np.zeros(nz), np.zeros(nz)
    tau, lev = np.zeros(max(M, 1)), np.zeros(max(M, 1), np.int64)
    for rep in range(nrep):
        np.random.seed(seed0 + rep)
        qm, i = LC._init(n, qvals, qprob)
        qs[rep] = qm
        for z in range(nz):
            lw[z] = np.log(qprob[z])
        dirty = True
        a = 0
        for t in range(T):
            if i >= n:
                break
            if dirty:
                _post(lw, post)
                mu2 = 0.0
                for z in range(nz):
                    pz[z] = min(1.0 - 1e-12, qvals[z] * P2[i])
                    mu2 += post[z] * pz[z]
                a = 1 if mu2 > P1[i] or (P2[i] > 0 and explore(mode, i, n, T - t, P1, P2, qvals, post, pz, mu2, M, tau, lev, term)) else 0
                dirty = False
            pt = P1[i] if a == 0 else min(1.0, qm * P2[i])
            y = np.random.random() < pt
            if a == 1:
                n2[rep] += 1.0
                for z in range(nz):
                    lw[z] += np.log(max(pz[z], 1e-300)) if y else np.log(1.0 - pz[z])
                dirty = True
            if y:
                i = LC._jump(i, n)
                dirty = True
        final[rep] = 100.0 * i / n
    return final, n2, qs


@njit(cache=True)
def sim_grg(n, T, P1, P2, qvals, qprob, tau, nrep, seed0):
    final, n2, qs = np.zeros(nrep), np.zeros(nrep), np.zeros(nrep)
    for rep in range(nrep):
        np.random.seed(seed0 + rep)
        qm, i = LC._init(n, qvals, qprob)
        qs[rep] = qm
        a = np.random.randint(0, 2)
        left = tau
        for t in range(T):
            if i >= n:
                break
            if left == 0:
                a = np.random.randint(0, 2)
                left = tau
            left -= 1
            n2[rep] += a
            if np.random.random() < (P1[i] if a == 0 else min(1.0, qm * P2[i])):
                i = LC._jump(i, n)
                left = tau
        final[rep] = 100.0 * i / n
    return final, n2, qs


def strat(x, q, Q, W):
    """media pos-estratificada em q e meia-largura de 90%."""
    m = sum(w * x[q == z].mean() for z, w in zip(Q, W))
    return float(m), float(1.645 * np.sqrt(sum(w * w * x[q == z].var(ddof=1) / (q == z).sum() for z, w in zip(Q, W))))
