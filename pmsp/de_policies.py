"""
pmsp/de_policies.py (Entrada 293, Ciclo 58)
===========================================
Escada de politicas e aprendizes da literatura de hiper-heuristicas no hospedeiro de evolucao diferencial (pmsp/de_host.py e pmsp/de_credit.py, congelados). Todos seguem a API dos seletores
(`select(s, t)`, `update(a, r, s, s2)`; r e' o credito, ja' normalizado pelo maximo corrente quando o credito nao e' a taxa de sucesso):
  Mix(q, seed)          mistura estacionaria: a estrategia a e' sorteada com probabilidade q[a] a cada geracao (rung B da escada)
  Sched(phases)         cronograma em malha aberta: lista de (geracao de inicio, estrategia) (rung C)
  GRG(tau, K, seed, thr) Random Gradient Generalizado (Lissovoi, Oliveto e Warwicker 2020): usa a estrategia ate' tau geracoes SEGUIDAS sem sucesso (sucesso = credito > thr), depois sorteia outra
                         ao acaso; tau = 1 e' o Random Gradient; com o credito `rel_incumbent` e thr = 0 o sucesso e' 'o incumbente melhorou' (praticavel: nao usa f_opt)
  SWUCB(W, c, K, seed)  UCB de janela deslizante (Garivier e Moulines 2011) com recompensa normalizada pelo maximo corrente na insercao, como o UCB1 de de_host
  UCBc(c, K, seed)      UCB1 com constante de exploracao c ajustavel (de_host.UCB1 fixa c = raiz de 2)
`run_policy` e' o laco de de_credit.run_de_credit para um seletor ja' construido (reproduz run_de_credit bit a bit para os mesmos seletores e sementes; tests/test_de_policies_entrada293.py).
"""
from __future__ import annotations

import numpy as np

from . import de_credit as DC
from . import de_host as DH


class Mix:
    def __init__(self, q, seed):
        self.q = np.asarray(q, float) / np.sum(q)
        self.rng = np.random.default_rng(seed)

    def select(self, s, t):
        return int(self.rng.choice(len(self.q), p=self.q))

    def update(self, a, r, s, s2):
        pass


class Sched:
    def __init__(self, phases):
        self.phases = sorted(phases)

    def select(self, s, t):
        a = self.phases[0][1]
        for start, arm in self.phases:
            if t >= start:
                a = arm
        return a

    def update(self, a, r, s, s2):
        pass


class GRG:
    def __init__(self, tau, K, seed, thr=0.0):
        self.tau, self.K, self.thr = int(tau), K, thr
        self.rng = np.random.default_rng(seed)
        self.cur, self.ct = int(self.rng.integers(0, K)), 0

    def select(self, s, t):
        if self.ct >= self.tau:
            self.cur, self.ct = int(self.rng.integers(0, self.K)), 0
        return self.cur

    def update(self, a, r, s, s2):
        if r > self.thr:
            self.ct = 0
        else:
            self.ct += 1


class SWUCB:
    def __init__(self, W, c, K, seed):
        self.W, self.c, self.K = int(W), c, K
        self.buf, self.n, self.s, self.rmax, self.t = [], np.zeros(K), np.zeros(K), 0.0, 0

    def select(self, s, t):
        self.t += 1
        z = np.flatnonzero(self.n == 0)
        if len(z):
            return int(z[0])
        lw = np.log(min(self.t, self.W))
        return int(np.argmax(self.s / self.n + self.c * np.sqrt(max(lw, 0.0) / self.n)))

    def update(self, a, r, s, s2):
        self.rmax = max(self.rmax, r)
        rn = r / self.rmax if self.rmax > 0 else 0.0
        if len(self.buf) == self.W:
            oa, orr = self.buf.pop(0)
            self.n[oa] -= 1
            self.s[oa] -= orr
        self.buf.append((a, rn))
        self.n[a] += 1
        self.s[a] += rn


class UCBc(DH.UCB1):
    def __init__(self, c, K, seed):
        super().__init__(K, seed)
        self.c = c

    def select(self, s, t):
        self.t += 1
        z = np.flatnonzero(self.n == 0)
        if len(z):
            return int(z[0])
        return int(np.argmax(self.rs / self.n + self.c * np.sqrt(np.log(self.t) / self.n)))


def run_policy(ifun, iinst, sel, seed, credit="success", T=1000, NP=100, D=10):
    """Laco de de_credit.run_de_credit para um seletor ja' construido. Devolve err, lg e a participacao de cada acao."""
    f, fopt = DH.bbob(ifun, iinst)
    rng = np.random.default_rng(seed)
    pop = rng.uniform(DH.LOW, DH.HIGH, size=(NP, D))
    fit = np.asarray(f(pop), dtype=float)
    best, stag, succ = float(fit.min()), 0, 1.0
    div = float(pop.std(axis=0).mean() / DH.STD0)
    s = DH.state_id(0, T, stag, div, succ)
    rmax = 0.0
    use = np.zeros(DH.NSTRAT)
    for t in range(T):
        a = sel.select(s, t)
        best_before, mean_before = float(fit.min()), float(fit.mean())
        succ = DH.generation(pop, fit, a, rng, f)
        nb = float(fit.min())
        r = DC.credit_value(credit, succ, best_before, nb, mean_before, fopt)
        if credit == "success":
            r_pass = r
        else:
            rmax = max(rmax, r)
            r_pass = r / rmax if rmax > 0 else 0.0
        if nb < best:
            best, stag = nb, 0
        else:
            stag += 1
        div = float(pop.std(axis=0).mean() / DH.STD0)
        s2 = DH.state_id(t + 1, T, stag, div, succ)
        sel.update(a, r_pass, s, s2)
        use[a] += 1
        s = s2
    err = best - fopt
    return dict(err=float(err), lg=float(np.log10(max(err, DH.FLOOR))), use=use / T)
