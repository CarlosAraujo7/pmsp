"""
pmsp/de_memory.py (Entrada 327, passo D, segunda parte): quanto vale a MEMORIA da execucao no DE real (D = 20, T = 600)?
O primeiro terco joga sempre a estrategia 0 (a melhor agregada); a execucao e' bifurcada nas geracoes 200 e 400, o que da' o erro final das 25 continuacoes (B, C) na MESMA execucao.
Qualquer regra que escolha B e C pelo que viu tem entao o seu valor exato em cada execucao, sem simular de novo.
Classes de regra (as duas conhecem a estrategia B que elas mesmas escolheram, e o erro ate' f_opt, que um otimizador real nao conhece):
  estado     log10 do erro, log10 da diversidade, dispersao da aptidao, estagnacao e sucesso da ultima geracao, no corte;
  historia   o estado mais as leituras a cada 50 geracoes desde o inicio e o sucesso medio de cada bloco de 50 geracoes.
Regras ajustadas por regressao do custo de cada acao, do fim para o comeco; o modelo (constante, ridge ou arvores) e' escolhido por validacao cruzada interna, e a classe da historia inclui os modelos do estado.
"""
from __future__ import annotations

import copy

import numpy as np

from . import de_host as DH

NP, D, K, STEP = 100, 20, DH.NSTRAT, 50


def _read(pop, fit, fopt, stag, succ):
    e = max(float(fit.min()) - fopt, DH.FLOOR)
    return [np.log10(e), np.log10(max(float(pop.std(axis=0).mean()), 1e-12)), np.log10(max(float(fit.mean()) - fopt, DH.FLOOR)) - np.log10(e), stag / 50.0, succ]


def _segment(pop, fit, rng, a, f, fopt, stag, g):
    """Joga g geracoes; devolve estagnacao, leituras a cada STEP geracoes e sucesso medio por bloco."""
    reads, blocks, acc = [], [], []
    for t in range(g):
        b = float(fit.min())
        s = DH.generation(pop, fit, a, rng, f)
        stag = 0 if float(fit.min()) < b else stag + 1
        acc.append(s)
        if (t + 1) % STEP == 0:
            reads.append(_read(pop, fit, fopt, stag, s))
            blocks.append(float(np.mean(acc)))
            acc = []
    return stag, reads, blocks


def fork_run(fun, inst, seed, seg=200):
    """Devolve s1 (5,), h1, s2 (K, 5), h2 (K, .), cost (K, K). h1 e h2 incluem o estado nas cinco primeiras colunas; h2 inclui h1."""
    f, fopt = DH.bbob(fun, inst)
    rng = np.random.default_rng(seed)
    pop = rng.uniform(DH.LOW, DH.HIGH, size=(NP, D))
    fit = np.asarray(f(pop), dtype=float)
    r0 = _read(pop, fit, fopt, 0, 1.0)[:3]
    stag, rd, bl = _segment(pop, fit, rng, 0, f, fopt, 0, seg)
    s1 = rd[-1]
    h1 = s1 + r0 + sum(rd[:-1], []) + bl
    S2, H2, cost = [], [], np.zeros((K, K))
    for B in range(K):
        p, ft, r = pop.copy(), fit.copy(), copy.deepcopy(rng)
        st, rd2, bl2 = _segment(p, ft, r, B, f, fopt, stag, seg)
        S2.append(rd2[-1])
        H2.append(rd2[-1] + sum(rd2[:-1], []) + bl2 + h1)
        for C in range(K):
            q, fq, rq = p.copy(), ft.copy(), copy.deepcopy(r)
            for _ in range(seg):
                DH.generation(q, fq, C, rq, f)
            cost[B, C] = np.log10(max(float(fq.min()) - fopt, DH.FLOOR))
    return np.array(s1), np.array(h1), np.array(S2), np.array(H2), cost


# ------------------------------------------------------------------------------------------------ regras
def _fit(kind, X, Y, seed):
    """Regressao de Y (n, K) em X; devolve a funcao que escolhe a acao de menor custo previsto."""
    if kind == "const":
        a = int(Y.mean(0).argmin())
        return lambda Z: np.full(len(Z), a)
    if kind == "ridge":
        from sklearn.linear_model import RidgeCV
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        m = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 4, 11)))
    else:
        from sklearn.ensemble import ExtraTreesRegressor
        m = ExtraTreesRegressor(60, min_samples_leaf=10, random_state=seed, n_jobs=1)
    c = Y.mean(1, keepdims=True)
    m.fit(X, Y - c)
    return lambda Z: m.predict(Z).argmin(1)


def folds(n, k, seed):
    return np.random.default_rng(seed).permutation(n) % k


def fit_policy(kind, X1, X2, cost, seed, k=4):
    """X1 (n, p1), X2 (n, K, p2), cost (n, K, K). Do fim para o comeco; o custo a seguir de cada B usa escolhas fora da amostra."""
    n, fo = len(cost), folds(len(cost), k, seed)
    G, last = np.zeros((n, K)), []
    for B in range(K):
        for j in range(k):
            tr, te = fo != j, fo == j
            G[te, B] = cost[te, B, _fit(kind, X2[tr, B], cost[tr, B], seed)(X2[te, B])]
        last.append(_fit(kind, X2[:, B], cost[:, B], seed))
    first = _fit(kind, X1, G, seed)

    def play(Z1, Z2):
        b = first(Z1)
        c = np.zeros(len(b), dtype=int)
        for B in np.unique(b):
            m = b == B
            c[m] = last[B](Z2[m, B])
        return b, c
    return play


def value_cv(cands, data, train_n, seed, outer=5, inner=4):
    """cands: lista de (tipo, X1, X2). Custo por execucao, fora da amostra, da regra escolhida por validacao interna."""
    cost = data
    n, fo, out = len(cost), folds(len(cost), outer, seed), np.zeros(len(cost))
    I = np.arange(n)
    for j in range(outer):
        tr = np.flatnonzero(fo != j)
        tr, te = np.random.default_rng(seed + 100 + j).permutation(tr)[:train_n], np.flatnonzero(fo == j)
        fi, sc = folds(len(tr), inner, seed + j), []
        for kind, X1, X2 in cands:
            v = np.zeros(len(tr))
            for q in range(inner):
                a, b = tr[fi != q], tr[fi == q]
                bb, cc = fit_policy(kind, X1[a], X2[a], cost[a], seed)(X1[b], X2[b])
                v[fi == q] = cost[b, bb, cc]
            sc.append(v.mean())
        kind, X1, X2 = cands[int(np.argmin(sc))]
        bb, cc = fit_policy(kind, X1[tr], X2[tr], cost[tr], seed)(X1[te], X2[te])
        out[te] = cost[I[te], bb, cc]
    return out
