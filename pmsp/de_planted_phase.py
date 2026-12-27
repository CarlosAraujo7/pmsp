"""
pmsp/de_planted_phase.py (Entrada 326, passo D da nona revisao): efeito plantado que MUDA COM A FASE, D = 20, T = 600.
Como pmsp/de_planted (Entrada 322): as 5 acoes sao copias de rand/1/bin; a copia boa funciona sempre e as outras perdem a geracao com probabilidade delta.
  design 'const'  a copia boa e' a mesma na execucao inteira: reproduz run_planted sorteio a sorteio;
  design 'phase'  a copia boa muda nos cortes 200 e 400 (sorteada entre as outras quatro). O vetor de geracoes perdidas e' o mesmo do desenho constante.
Alem dos sete aprendizes: seg_eps e seg_ucb (pmsp/de_ctx20, uma tabela por terco, isto e', conhecem os cortes) e etc_restart (explore-then-commit reiniciado em cada corte).
"""
from __future__ import annotations

import numpy as np

from . import de_credit as DC
from . import de_ctx20 as CX
from . import de_host as DH
from .de_planted import BASE


class ETCRestart:
    def __init__(self, K, seed):
        self.K, self.g = K, -1

    def select(self, s, t):
        if CX.seg_of(t) != self.g:
            self.g, self.e = CX.seg_of(t), DH.ETC(self.K, 0)
        return self.e.select(s, t)

    def update(self, a, r, s, s2, t):
        self.e.update(a, r, s, s2)


TIMED = {**CX.SEG, "etc_restart": ETCRestart}


def good_copies(seed, T, design):
    coin = np.random.default_rng(seed + 15_485_863)
    k = int(coin.integers(0, DH.NSTRAT))
    u = coin.random(T)
    ks = [k]
    for _ in range(2):
        ks.append((ks[-1] + int(coin.integers(1, DH.NSTRAT))) % DH.NSTRAT if design == "phase" else k)
    return ks, u


def run(ifun, iinst, method, seed, credit, delta, design, T=600, NP=100, D=20):
    """Devolve (log10 do erro, fracao das geracoes na copia boa do momento)."""
    f, fopt = DH.bbob(ifun, iinst)
    rng = np.random.default_rng(seed)
    ks, u = good_copies(seed, T, design)
    timed = method in TIMED
    sel = None if method == "oracle" else (TIMED[method](DH.NSTRAT, seed + 7_919) if timed else DH.make_selector(method, DH.NSTRAT, seed + 7_919))
    pop = rng.uniform(DH.LOW, DH.HIGH, size=(NP, D))
    fit = np.asarray(f(pop), dtype=float)
    best, stag, succ = float(fit.min()), 0, 1.0
    s = DH.state_id(0, T, stag, float(pop.std(axis=0).mean() / DH.STD0), succ)
    rmax, hits = 0.0, 0
    for t in range(T):
        k = ks[CX.seg_of(t)]
        a = k if sel is None else sel.select(s, t)
        hits += a == k
        bb, mb = float(fit.min()), float(fit.mean())
        succ = 0.0 if (a != k and u[t] < delta) else DH.generation(pop, fit, BASE, rng, f)
        nb = float(fit.min())
        r = DC.credit_value(credit, succ, bb, nb, mb, fopt)
        if credit != "success":
            rmax = max(rmax, r)
            r = r / rmax if rmax > 0 else 0.0
        best, stag = (nb, 0) if nb < best else (best, stag + 1)
        s2 = DH.state_id(t + 1, T, stag, float(pop.std(axis=0).mean() / DH.STD0), succ)
        if sel is not None:
            sel.update(a, r, s, s2, t) if timed else sel.update(a, r, s, s2)
        s = s2
    return float(np.log10(max(best - fopt, DH.FLOOR))), hits / T
