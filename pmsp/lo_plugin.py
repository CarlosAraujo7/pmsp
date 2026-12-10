"""
pmsp/lo_plugin.py (Entrada 302, Ciclo 65: a politica offline de estado AFINADA POR DADOS)
========================================================================================
Na Entrada 300 a melhor politica offline (t, i) usava o modelo VERDADEIRO (tabelas e prior de q): e' um limite superior do que uma afinacao offline alcancaria. Aqui ela e' construida so' com DADOS: as mesmas
execucoes de afinacao do aprendiz com tabelas aprendidas (`ratio_ts`, pmsp/lo_ctx.py; sementes 300.000.000+, operador sorteado a cada decisao), sem saber que ha' tres valores de q nem quais sao.
  1. modelo estimado (plug-in): P(melhora) do RLS_1 por nivel (tabela suavizada, como no ratio_ts) e, para o RLS_2, P2_r(i) = min(1, q_r f(i)) com f(i) e os q_r por execucao estimados por maxima verossimilhanca
     alternada (q_r numa grade log-uniforme de 81 pontos em [0,05; 20]; f por nivel com janela suavizada; normalizacao: mediana dos q_r = 1);
  2. prior empirica: os log q_r estimados resumidos em K = 5 atomos (pontos medios dos quintis, pesos iguais), sem usar o numero verdadeiro de valores de q;
  3. politica: a melhor (t, i) em 50 blocos sob o modelo estimado (pmsp/lo_ti.py, mesma subida de gradiente, pontos iniciais: o cronograma validado da Entrada 292 e a miope sob o modelo estimado);
  4. avaliacao EXATA da politica obtida sob o modelo VERDADEIRO (q em {0,3; 1; 3}, equiprovaveis): o valor nao tem ruido de simulacao.
"""
from __future__ import annotations

import numpy as np
from numba import njit

from . import lo_ctx as LC


@njit(cache=True)
def sim_explore_runs(n, T, P1, P2, qvals, qprob, nrep, seed0):
    """Execucoes de afinacao com operador ao acaso (mesmo fluxo de sorteios de lo_ctx.sim_explore): contagens POR EXECUCAO do RLS_2 (att2, suc2 [nrep, n+1]) e agregadas do RLS_1 (att1, suc1 [n+1])."""
    att2 = np.zeros((nrep, n + 1))
    suc2 = np.zeros((nrep, n + 1))
    att1 = np.zeros(n + 1)
    suc1 = np.zeros(n + 1)
    for rep in range(nrep):
        np.random.seed(seed0 + rep)
        qm, i = LC._init(n, qvals, qprob)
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
            if a == 0:
                att1[i] += 1.0
                if y:
                    suc1[i] += 1.0
            else:
                att2[rep, i] += 1.0
                if y:
                    suc2[rep, i] += 1.0
            if y:
                i = LC._jump(i, n)
    return att2, suc2, att1, suc1


def _smooth(att, suc, min_att=200):
    a = np.vstack([att, att])
    s = np.vstack([suc, suc])
    return LC.smooth_tables(a, s, min_att)[0]


def estimate(att2, suc2, att1, suc1, iters=30, min_att=200):
    """Maxima verossimilhanca alternada de f (por nivel) e q_r (por execucao). Devolve (P1m [n+1], f [n+1], qhat [nrep])."""
    nrep, m = att2.shape
    P1m = _smooth(att1, suc1, min_att)
    grid = np.exp(np.linspace(np.log(0.05), np.log(20.0), 81))
    f = _smooth(att2.sum(0), suc2.sum(0), min_att)
    q = np.ones(nrep)
    for _ in range(iters):
        p = np.clip(grid[:, None] * f[None, :], 1e-9, 1 - 1e-9)                    # [G, m]
        ll = suc2 @ np.log(p).T + (att2 - suc2) @ np.log(1 - p).T                   # [nrep, G]
        q = grid[np.argmax(ll, axis=1)]
        q = q / np.median(q)
        # f per level: weighted ratio successes / (q-weighted attempts), with the same window smoothing
        num, den = suc2.sum(0), (q[:, None] * att2).sum(0)
        f_new = np.zeros(m)
        for i in range(m):
            h = 0
            while True:
                lo, hi = max(0, i - h), min(m, i + h + 1)
                if att2[:, lo:hi].sum() >= min_att or (lo == 0 and hi == m):
                    break
                h += 1
            f_new[i] = (num[lo:hi].sum() + 0.5) / (den[lo:hi].sum() + 1.0)
        f = f_new
    return P1m, f, q


def atoms(qhat, K=5):
    """K atomos de pesos iguais: os pontos medios (em log) dos K quantis de qhat."""
    lq = np.sort(np.log(qhat))
    parts = np.array_split(lq, K)
    return np.exp(np.array([np.median(p) for p in parts])), np.full(K, 1.0 / K)


def plugin_tabs(P1m, f, qa):
    return [(np.ascontiguousarray(P1m), np.ascontiguousarray(np.minimum(1.0, q * f))) for q in qa]
