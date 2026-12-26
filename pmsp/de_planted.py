"""
pmsp/de_planted.py (Entrada 322, camada D2 da oitava revisao): CONTROLE POSITIVO dos aprendizes do DE em D = 20.
As 5 acoes sao copias da mesma estrategia (rand/1/bin, a melhor estrategia agregada da Entrada 320). Em cada execucao, uma copia k, sorteada e oculta, funciona sempre;
as outras 4 perdem a geracao com probabilidade delta (nada acontece: nem avaliacoes, nem sucesso). As copias sao trocaveis, entao nenhuma escolha offline sabe k:
o melhor competidor sem informacao e' uma copia fixa ou a escolha uniforme, e o que passar disso e' aprendizado na execucao. O oraculo joga sempre k.
Seletores e creditos sao os das Entradas 314 e 316 (pmsp/de_host.make_selector, pmsp/de_credit.credit_value). delta = 0: todas as politicas coincidem.
"""
from __future__ import annotations

import numpy as np

from . import de_credit as DC
from . import de_host as DH

BASE = 0


def run_planted(ifun, iinst, method, seed, credit, delta, T=600, NP=100, D=20):
    """method: 'oracle', 'fixed', 'rand' ou um aprendiz do hospedeiro. Devolve (log10 do erro, fracao das geracoes na copia k)."""
    f, fopt = DH.bbob(ifun, iinst)
    rng = np.random.default_rng(seed)
    coin = np.random.default_rng(seed + 15_485_863)
    k = int(coin.integers(0, DH.NSTRAT))
    lost = coin.random(T) < delta
    sel = None if method in ("oracle", "fixed") else DH.make_selector(method, DH.NSTRAT, seed + 7_919)
    pop = rng.uniform(DH.LOW, DH.HIGH, size=(NP, D))
    fit = np.asarray(f(pop), dtype=float)
    best, stag, succ = float(fit.min()), 0, 1.0
    s = DH.state_id(0, T, stag, float(pop.std(axis=0).mean() / DH.STD0), succ)
    rmax, hits = 0.0, 0
    for t in range(T):
        a = k if method == "oracle" else (0 if method == "fixed" else sel.select(s, t))
        hits += a == k
        bb, mb = float(fit.min()), float(fit.mean())
        succ = 0.0 if (a != k and lost[t]) else DH.generation(pop, fit, BASE, rng, f)
        nb = float(fit.min())
        r = DC.credit_value(credit, succ, bb, nb, mb, fopt)
        if credit != "success":
            rmax = max(rmax, r)
            r = r / rmax if rmax > 0 else 0.0
        best, stag = (nb, 0) if nb < best else (best, stag + 1)
        s2 = DH.state_id(t + 1, T, stag, float(pop.std(axis=0).mean() / DH.STD0), succ)
        if sel is not None:
            sel.update(a, r, s, s2)
        s = s2
    return float(np.log10(max(best - fopt, DH.FLOOR))), hits / T
