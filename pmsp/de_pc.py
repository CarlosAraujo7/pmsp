"""
pmsp/de_pc.py (Entrada 294, Ciclo 59)
=====================================
CONTROLE DE PARAMETROS NO DE/BBOB: a auditoria de orcamento justo aplicada a' adaptacao de (F, CR), onde o aprendizado online e' o estado da arte (jDE, JADE, SHADE) e o credito (a melhora do filho sobre o alvo) nao e'
a taxa de sucesso por estrategia das Entradas 289-293. O operador e' COMUM a todos os metodos, de modo que so' a regra de controle de (F, CR) muda:
  DE/current-to-pbest/1/bin com arquivo externo (JADE, Zhang e Sanderson 2009):  v_i = x_i + F_i (x_pbest - x_i) + F_i (x_r1 - x_r2~),  x_pbest sorteado entre os 10% melhores (p = 0,1 fixo para todos, tambem para o SHADE),
  x_r1 da populacao, x_r2~ da uniao da populacao com o arquivo, todos distintos do alvo; cruzamento binomial com CR_i e um indice forcado; componentes fora do dominio [-5, 5] recebem o ponto medio entre o limite e o
  pai (regra do JADE e do SHADE); o alvo e' substituido se o filho nao for pior e, se for estritamente melhor, o pai entra no arquivo (tamanho NP, remocao ao acaso). NP = 100, T = 1000 geracoes (100.100 avaliacoes), D = 10.
Controladores (todos com a mesma interface `params(t, pop, fit, rng) -> (F, CR)` por vetor-alvo e `update(t, F, CR, succ, rep, delta)`):
  Static(F, CR)            um par fixo (rung A da escada, validado por funcao no ajuste)
  RandGrid(pairs)          a cada alvo e geracao um par sorteado ao acaso da grade de 12 pares (o CONTROLE ALEATORIO sobre as mesmas acoes)
  RandCont()               F ~ U[0,1; 1], CR ~ U[0, 1] por alvo (controle aleatorio continuo, sensibilidade)
  Mix(q)                   a cada alvo um par sorteado com probabilidades q sobre a grade (rung B)
  Sched(phases)            cronograma em malha aberta de pares (rung C)
  JDE(tau1, tau2)          autoadaptacao de Brest et al. 2006: cada individuo carrega (F, CR); F' = 0,1 + 0,9 U com probabilidade tau1, CR' = U com tau2; o filho que substitui o alvo herda (F', CR')
  JADE(c)                  mu_F, mu_CR iniciais 0,5; CR ~ N(mu_CR; 0,1) em [0, 1], F ~ Cauchy(mu_F; 0,1) (redrawn se <= 0, 1 se > 1); mu_CR = (1-c) mu_CR + c media(S_CR), mu_F = (1-c) mu_F + c Lehmer(S_F)
  SHADE(H)                 memoria de historico de sucesso de tamanho H (Tanabe e Fukunaga 2013): indice aleatorio por alvo; medias de Lehmer ponderadas pela melhora; valor terminal de CR; ponteiro circular
O desempenho e' o de de_host: log10 do erro final f_best - f_opt com piso 1e-8. Sementes fixas.
"""
from __future__ import annotations

import numpy as np

from . import de_host as DH

LOW, HIGH, FLOOR = DH.LOW, DH.HIGH, DH.FLOOR
F_GRID = (0.3, 0.5, 0.7, 0.9)
CR_GRID = (0.1, 0.5, 0.9)
PAIRS = [(F, CR) for F in F_GRID for CR in CR_GRID]
DEFAULT_PAIR = PAIRS.index((0.5, 0.9))
P_BEST = 0.1


# ------------------------------------------------------------------------------------------------ operador
def generation(pop, fit, arch, narch, F, CR, rng, f):
    """Uma geracao de DE/current-to-pbest/1/bin com arquivo; atualiza pop, fit e arch no lugar.
    Devolve (narch, succ, rep, delta): succ = filho estritamente melhor; rep = filho nao pior (substitui); delta = melhora (fit antigo - fit do filho)."""
    NP, D = pop.shape
    i = np.arange(NP)
    top = max(2, int(round(P_BEST * NP)))
    pb = np.argsort(fit, kind="stable")[rng.integers(0, top, NP)]
    r1 = (i + 1 + rng.integers(0, NP - 1, NP)) % NP
    n_u = NP + narch
    r2 = rng.integers(0, n_u, NP)
    bad = (r2 == i) | (r2 == r1)
    while bad.any():
        r2[bad] = rng.integers(0, n_u, int(bad.sum()))
        bad = (r2 == i) | (r2 == r1)
    U = pop if narch == 0 else np.vstack([pop, arch[:narch]])
    v = pop + F[:, None] * (pop[pb] - pop) + F[:, None] * (pop[r1] - U[r2])
    v = np.where(v < LOW, (LOW + pop) / 2.0, v)
    v = np.where(v > HIGH, (HIGH + pop) / 2.0, v)
    mask = rng.random((NP, D)) < CR[:, None]
    mask[i, rng.integers(0, D, NP)] = True
    u = np.where(mask, v, pop)
    fu = np.asarray(f(u), dtype=float)
    succ = fu < fit
    rep = fu <= fit
    delta = fit - fu
    if succ.any():
        new = pop[succ].copy()
        allp = new if narch == 0 else np.vstack([arch[:narch], new])
        if len(allp) > NP:
            allp = allp[rng.choice(len(allp), NP, replace=False)]
        arch[:len(allp)] = allp
        narch = len(allp)
    pop[rep] = u[rep]
    fit[rep] = fu[rep]
    return narch, succ, rep, delta


# ------------------------------------------------------------------------------------------------ controladores
class Static:
    def __init__(self, F, CR): self.F, self.CR = float(F), float(CR)
    def params(self, t, pop, fit, rng):
        n = len(pop)
        return np.full(n, self.F), np.full(n, self.CR)
    def update(self, t, F, CR, succ, rep, delta): pass


class RandGrid:
    def __init__(self, pairs=PAIRS): self.P = np.asarray(pairs, float)
    def params(self, t, pop, fit, rng):
        k = rng.integers(0, len(self.P), len(pop))
        return self.P[k, 0].copy(), self.P[k, 1].copy()
    def update(self, t, F, CR, succ, rep, delta): pass


class RandCont:
    def params(self, t, pop, fit, rng):
        n = len(pop)
        return 0.1 + 0.9 * rng.random(n), rng.random(n)
    def update(self, t, F, CR, succ, rep, delta): pass


class Mix:
    def __init__(self, q, pairs=PAIRS):
        self.q = np.asarray(q, float) / np.sum(q)
        self.P = np.asarray(pairs, float)
    def params(self, t, pop, fit, rng):
        k = rng.choice(len(self.q), size=len(pop), p=self.q)
        return self.P[k, 0].copy(), self.P[k, 1].copy()
    def update(self, t, F, CR, succ, rep, delta): pass


class Sched:
    def __init__(self, phases, pairs=PAIRS):
        self.phases, self.P = sorted((int(s), int(k)) for s, k in phases), pairs
    def params(self, t, pop, fit, rng):
        k = self.phases[0][1]
        for start, arm in self.phases:
            if t >= start:
                k = arm
        n = len(pop)
        return np.full(n, self.P[k][0]), np.full(n, self.P[k][1])
    def update(self, t, F, CR, succ, rep, delta): pass


class JDE:
    def __init__(self, tau1=0.1, tau2=0.1, NP=100):
        self.t1, self.t2 = tau1, tau2
        self.Fi, self.CRi = np.full(NP, 0.5), np.full(NP, 0.9)
        self.Ft = self.CRt = None
    def params(self, t, pop, fit, rng):
        n = len(pop)
        self.Ft = np.where(rng.random(n) < self.t1, 0.1 + 0.9 * rng.random(n), self.Fi)
        self.CRt = np.where(rng.random(n) < self.t2, rng.random(n), self.CRi)
        return self.Ft.copy(), self.CRt.copy()
    def update(self, t, F, CR, succ, rep, delta):
        self.Fi = np.where(rep, self.Ft, self.Fi)
        self.CRi = np.where(rep, self.CRt, self.CRi)


def _cauchy_f(mu, rng):
    """F ~ Cauchy(mu, 0,1): redrawn while <= 0 and set to 1 when > 1 (JADE e SHADE). mu: escalar ou vetor."""
    mu = np.asarray(mu, float)
    n = mu.shape[0] if mu.ndim else None
    shape = (n,) if n is not None else ()
    f = mu + 0.1 * np.tan(np.pi * (rng.random(shape) - 0.5))
    bad = f <= 0.0
    while np.any(bad):
        fresh = mu + 0.1 * np.tan(np.pi * (rng.random(shape) - 0.5))
        f = np.where(bad, fresh, f)
        bad = f <= 0.0
    return np.minimum(f, 1.0)


class JADE:
    def __init__(self, c=0.1):
        self.c, self.muF, self.muCR = c, 0.5, 0.5
    def params(self, t, pop, fit, rng):
        n = len(pop)
        CR = np.clip(rng.normal(self.muCR, 0.1, n), 0.0, 1.0)
        F = _cauchy_f(np.full(n, self.muF), rng)
        return F, CR
    def update(self, t, F, CR, succ, rep, delta):
        if succ.any():
            sF, sCR = F[succ], CR[succ]
            self.muCR = (1.0 - self.c) * self.muCR + self.c * float(sCR.mean())
            self.muF = (1.0 - self.c) * self.muF + self.c * float((sF ** 2).sum() / sF.sum())


class SHADE:
    TERMINAL = -1.0
    def __init__(self, H=100):
        self.H, self.MF, self.MCR, self.k = int(H), np.full(int(H), 0.5), np.full(int(H), 0.5), 0
        self.r = None
    def params(self, t, pop, fit, rng):
        n = len(pop)
        self.r = rng.integers(0, self.H, n)
        mcr, mf = self.MCR[self.r], self.MF[self.r]
        CR = np.where(mcr < 0.0, 0.0, np.clip(rng.normal(np.where(mcr < 0.0, 0.0, mcr), 0.1), 0.0, 1.0))
        F = _cauchy_f(mf, rng)
        return F, CR
    def update(self, t, F, CR, succ, rep, delta):
        if not succ.any():
            return
        d = delta[succ]
        w = d / d.sum()
        sF, sCR = F[succ], CR[succ]
        self.MF[self.k] = float((w * sF ** 2).sum() / (w * sF).sum())
        if self.MCR[self.k] < 0.0 or sCR.max() == 0.0:
            self.MCR[self.k] = self.TERMINAL
        else:
            self.MCR[self.k] = float((w * sCR ** 2).sum() / (w * sCR).sum())
        self.k = (self.k + 1) % self.H


# ------------------------------------------------------------------------------------------------ execucao
def run_pc(ifun, iinst, ctl, seed, T=1000, NP=100, D=10):
    """Uma execucao: devolve err, lg e o log10 do erro do melhor nas geracoes 250, 500, 750 (descritivo)."""
    f, fopt = DH.bbob(ifun, iinst)
    rng = np.random.default_rng(seed)
    pop = rng.uniform(LOW, HIGH, size=(NP, D))
    fit = np.asarray(f(pop), dtype=float)
    arch, narch = np.zeros((NP, D)), 0
    marks = {}
    for t in range(T):
        F, CR = ctl.params(t, pop, fit, rng)
        narch, succ, rep, delta = generation(pop, fit, arch, narch, F, CR, rng, f)
        ctl.update(t, F, CR, succ, rep, delta)
        if t + 1 in (250, 500, 750):
            marks[t + 1] = float(np.log10(max(float(fit.min()) - fopt, FLOOR)))
    err = float(fit.min()) - fopt
    nan = float("nan")
    return dict(err=float(err), lg=float(np.log10(max(err, FLOOR))), lg250=marks.get(250, nan), lg500=marks.get(500, nan), lg750=marks.get(750, nan))
