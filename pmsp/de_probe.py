"""
pmsp/de_probe.py (Entrada 297, Ciclo 61)
========================================
SONDA E COMPROMISSO (probe-then-commit) no hospedeiro DE/BBOB (pmsp/de_host.py, congelado) com o ROTULO DA FUNCAO OCULTO: o aprendiz com estrutura da Fase 3.
A execucao comeca com uma SONDA de K geracoes em que a estrategia muda a cada geracao em blocos balanceados de cinco (uma permutacao aleatoria das cinco estrategias por bloco), de modo que a sonda e' ela
mesma o controle aleatorio; observa-se o retorno da propria execucao (nunca f_opt); depois o aprendiz COMPROMETE-SE com uma unica estrategia B para as T - K geracoes restantes.
Caracteristicas da sonda (todas invariantes a uma translacao e a uma mudanca de escala positiva de f, logo nao usam f_opt, que e' desconhecido num problema de caixa-preta):
  s_a   taxa media de sucesso das geracoes em que a estrategia a foi usada (blocos balanceados: a mesma janela de tempo para as cinco)
  ldiv  log10 da razao entre a diversidade (media dos desvios por dimensao) no fim da sonda e na populacao inicial
  lspr  log10 da razao entre a dispersao da aptidao (mediana menos melhor) no fim da sonda e na inicial
  imp   melhora relativa do incumbente: (melhor inicial - melhor atual) / (mediana inicial - melhor inicial)
  stag  fracao das ultimas 20 geracoes da sonda sem novo incumbente
AVALIACAO PAREADA: apos a sonda o estado (populacao, aptidao, gerador) e' BIFURCADO e cada continuacao B = 0..4 e' rodada do MESMO estado; um aprendiz que escolhe B a partir das caracteristicas obtem exatamente o
erro final da bifurcacao B (e' a execucao que ele teria feito: o gerador copiado continua o mesmo fluxo). Assim todos os aprendizes e degraus da familia sao avaliados nas mesmas execucoes.
Modelo de classe: LDA com encolhimento (uma matriz de covariancia comum, probabilidades a priori uniformes), ajustada nas instancias de ajuste; a decisao de Bayes escolhe a continuacao que minimiza o log-erro
final esperado sob a posteriori da classe (tabela G[c, B] = media de ajuste do log-erro final da funcao c com a continuacao B).
"""
from __future__ import annotations

import copy

import numpy as np

from . import de_host as DH

NP, D, T = 100, 10, 1000
NS = DH.NSTRAT
FEATS_MIX = ["s0", "s1", "s2", "s3", "s4", "ldiv", "lspr", "imp", "stag"]
FEATS_FIX = ["s", "ldiv", "lspr", "imp", "stag"]


def features(sa, ra, best0, med0, div0, best, med, div, bests, mix=True):
    """Caracteristicas da sonda (ver o docstring do modulo). sa: estrategias usadas; ra: taxas de sucesso; bests: melhor aptidao ao fim de cada geracao."""
    sa, ra = np.asarray(sa), np.asarray(ra, float)
    spr0 = max(med0 - best0, 1e-300)
    spr = max(med - best, 1e-300)
    bs = np.asarray(bests[-21:], float)
    stag = float(np.mean(np.diff(bs) >= 0)) if len(bs) > 1 else 0.0
    tail = [float(np.log10(max(div / div0, 1e-12))), float(np.log10(max(spr / spr0, 1e-12))), float((best0 - best) / spr0), stag]
    if mix:
        return [float(np.mean(ra[sa == a])) if np.any(sa == a) else 0.0 for a in range(NS)] + tail
    return [float(np.mean(ra))] + tail


def probe_and_fork(fun, inst, seed, Ks, T=T, probe="mix", arm=0, problem=None, NP=NP, D=D):
    """Roda a sonda ate' max(Ks) e, em cada K, bifurca o estado e roda as cinco continuacoes ate' T. Devolve uma linha por K:
    dict(fun, inst, seed_i?, K, <caracteristicas>, lg0..lg4). `problem` = (f, fopt) permite um objetivo de teste; por padrao BBOB (fun, inst). probe = 'mix' (estrategia aleatoria balanceada) ou 'fixed' (a estrategia `arm`)."""
    f, fopt = problem if problem is not None else DH.bbob(fun, inst)
    rng = np.random.default_rng(seed)
    pop = rng.uniform(DH.LOW, DH.HIGH, size=(NP, D))
    fit = np.asarray(f(pop), dtype=float)
    srng = np.random.default_rng(seed + 31_337)
    best0, med0 = float(fit.min()), float(np.median(fit))
    div0 = float(pop.std(axis=0).mean() / DH.STD0)
    sa, ra, bests = [], [], []
    rows, t, perm = [], 0, None
    for K in Ks:
        while t < K:
            if probe == "mix":
                if t % 5 == 0:
                    perm = srng.permutation(5)
                a = int(perm[t % 5])
            else:
                a = int(arm)
            r = DH.generation(pop, fit, a, rng, f)
            sa.append(a)
            ra.append(r)
            bests.append(float(fit.min()))
            t += 1
        x = features(sa, ra, best0, med0, div0, float(fit.min()), float(np.median(fit)), float(pop.std(axis=0).mean() / DH.STD0), bests, mix=(probe == "mix"))
        row = dict(K=K, **dict(zip(FEATS_MIX if probe == "mix" else FEATS_FIX, x)))
        for B in range(NS):
            p2, f2, r2 = pop.copy(), fit.copy(), copy.deepcopy(rng)
            for _ in range(T - K):
                DH.generation(p2, f2, B, r2, f)
            row[f"lg{B}"] = float(np.log10(max(float(f2.min()) - fopt, DH.FLOOR)))
        rows.append(row)
    return rows


# ------------------------------------------------------------------------------------------------ modelo de classe
class LDA:
    """Analise discriminante linear com encolhimento da covariancia comum para a identidade escalada; probabilidades a priori uniformes."""

    def __init__(self, shrink=0.2):
        self.shrink = shrink

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        Z = (X - self.mu) / self.sd
        self.cl = np.unique(y)
        self.M = np.array([Z[y == c].mean(0) for c in self.cl])
        R = np.vstack([Z[y == c] - self.M[i] for i, c in enumerate(self.cl)])
        S = R.T @ R / max(len(R) - len(self.cl), 1)
        S = (1 - self.shrink) * S + self.shrink * np.eye(S.shape[0]) * np.trace(S) / S.shape[0]
        self.P = np.linalg.inv(S + 1e-6 * np.eye(S.shape[0]))
        return self

    def post(self, X):
        Z = (np.asarray(X, float) - self.mu) / self.sd
        d = Z[:, None, :] - self.M[None, :, :]
        ll = -0.5 * np.einsum("nci,ij,ncj->nc", d, self.P, d)
        ll -= ll.max(1, keepdims=True)
        p = np.exp(ll)
        return p / p.sum(1, keepdims=True)


def class_table(df, classes):
    """G[c, B] = media do log-erro final da continuacao B nas linhas de ajuste da classe c (menor e' melhor)."""
    return np.array([[df[df.fun == c][f"lg{B}"].mean() for B in range(NS)] for c in classes])


def decide_bayes(P, G):
    """Decisao de Bayes: a continuacao que minimiza o log-erro final esperado sob a posteriori da classe."""
    return (np.asarray(P) @ np.asarray(G)).argmin(1)


def decide_map(P, G):
    """Decisao pela classe mais provavel: a melhor continuacao dessa classe."""
    return np.asarray(G)[np.asarray(P).argmax(1)].argmin(1)
