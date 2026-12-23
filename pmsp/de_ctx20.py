"""
pmsp/de_ctx20.py (Entrada 316, camada C1 da setima revisao cega)
================================================================
Aprendizes online que CONHECEM O TEMPO, com credito alinhado, no hospedeiro DE congelado (pmsp/de_host.py, pmsp/de_credit.py).
O contexto e' o segmento de tempo (os mesmos cortes do cronograma validado da Entrada 313: 0-199, 200-399, 400-599); em cada
segmento o aprendiz mantem estatisticas proprias das 5 estrategias, de modo que pode aprender um cronograma DENTRO da execucao:
  seg_eps  epsilon-guloso por segmento (epsilon = 0.1; desempate aleatorio; cada estrategia tentada uma vez no inicio do segmento);
  seg_ucb  UCB1 por segmento (recompensa ja' normalizada em [0, 1]; C = raiz de 2; cada estrategia uma vez no inicio).
O credito vem de pmsp/de_credit (success, log_incumbent = limite superior com f_opt, rel_incumbent = praticavel), normalizado
pelo maximo corrente como em run_de_credit. run_ctx20 reproduz run_de_credit linha a linha quando o seletor e' do hospedeiro.
"""
from __future__ import annotations

import numpy as np

from . import de_credit as DC
from . import de_host as DH

CUTS = (200, 400)


def seg_of(t):
    return 0 if t < CUTS[0] else (1 if t < CUTS[1] else 2)


class SegEps:
    def __init__(self, K, seed, eps=0.1):
        self.K, self.rng, self.eps = K, np.random.default_rng(seed), eps
        self.n, self.rs = np.zeros((3, K)), np.zeros((3, K))

    def select(self, s, t):
        g = seg_of(t)
        z = np.flatnonzero(self.n[g] == 0)
        if len(z):
            return int(z[0])
        if self.rng.random() < self.eps:
            return int(self.rng.integers(0, self.K))
        m = self.rs[g] / self.n[g]
        return int(self.rng.choice(np.flatnonzero(m == m.max())))

    def update(self, a, r, s, s2, t):
        g = seg_of(t)
        self.n[g, a] += 1
        self.rs[g, a] += r


class SegUCB:
    def __init__(self, K, seed):
        self.K = K
        self.n, self.rs = np.zeros((3, K)), np.zeros((3, K))

    def select(self, s, t):
        g = seg_of(t)
        z = np.flatnonzero(self.n[g] == 0)
        if len(z):
            return int(z[0])
        tot = self.n[g].sum()
        return int(np.argmax(self.rs[g] / self.n[g] + np.sqrt(2.0) * np.sqrt(np.log(tot) / self.n[g])))

    def update(self, a, r, s, s2, t):
        g = seg_of(t)
        self.n[g, a] += 1
        self.rs[g, a] += r


SEG = {"seg_eps": SegEps, "seg_ucb": SegUCB}


def run_ctx20(ifun, iinst, method, seed, credit, T=600, NP=100, D=20):
    if method not in SEG:
        return DC.run_de_credit(ifun, iinst, method, seed, credit, T=T, NP=NP, D=D)
    f, fopt = DH.bbob(ifun, iinst)
    rng = np.random.default_rng(seed)
    sel = SEG[method](DH.NSTRAT, seed + 7_919)
    pop = rng.uniform(DH.LOW, DH.HIGH, size=(NP, D))
    fit = np.asarray(f(pop), dtype=float)
    best = float(fit.min())
    rmax = 0.0
    for t in range(T):
        a = sel.select(None, t)
        best_before, mean_before = float(fit.min()), float(fit.mean())
        succ = DH.generation(pop, fit, a, rng, f)
        nb = float(fit.min())
        r = DC.credit_value(credit, succ, best_before, nb, mean_before, fopt)
        if credit == "success":
            r_pass = r
        else:
            rmax = max(rmax, r)
            r_pass = r / rmax if rmax > 0 else 0.0
        sel.update(a, r_pass, None, None, t)
        best = min(best, nb)
    err = best - fopt
    return dict(err=float(err), lg=float(np.log10(max(err, DH.FLOOR))))
