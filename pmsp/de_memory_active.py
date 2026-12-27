"""
pmsp/de_memory_active.py (Entrada 328, passo C da decima revisao): o teste de memoria da Entrada 327 com um primeiro terco que EXPERIMENTA as cinco estrategias em rodizio (uma por geracao).
A historia passa a ter, por bloco de 50 geracoes e por estrategia, o sucesso medio e a melhora media do incumbente (em decadas). Estado, bifurcacoes, custos e regras sao os de pmsp/de_memory.
"""
from __future__ import annotations

import copy

import numpy as np

from . import de_host as DH
from .de_memory import D, K, NP, STEP, _read, _segment


def explore(pop, fit, rng, f, fopt, g):
    """g geracoes em rodizio; devolve estagnacao, leituras, sucesso por bloco e as estatisticas por estrategia (g/STEP, K, 2)."""
    stag, reads, blocks, per = 0, [], [], np.zeros((g // STEP, K, 2))
    for t in range(g):
        a, j, b = t % K, t // STEP, float(fit.min())
        s = DH.generation(pop, fit, a, rng, f)
        nb = float(fit.min())
        stag = 0 if nb < b else stag + 1
        per[j, a] += (s, np.log10(max(b - fopt, DH.FLOOR)) - np.log10(max(nb - fopt, DH.FLOOR)))
        if (t + 1) % STEP == 0:
            reads.append(_read(pop, fit, fopt, stag, s))
            blocks.append(float(per[j, :, 0].sum() / STEP))
    return stag, reads, blocks, per / (STEP / K)


def fork_run(fun, inst, seed, seg=200):
    """Como de_memory.fork_run; h1 = estado + leituras + blocos + estatisticas por estrategia."""
    f, fopt = DH.bbob(fun, inst)
    rng = np.random.default_rng(seed)
    pop = rng.uniform(DH.LOW, DH.HIGH, size=(NP, D))
    fit = np.asarray(f(pop), dtype=float)
    r0 = _read(pop, fit, fopt, 0, 1.0)[:3]
    stag, rd, bl, per = explore(pop, fit, rng, f, fopt, seg)
    s1 = rd[-1]
    h1 = s1 + r0 + sum(rd[:-1], []) + bl + per.ravel().tolist() + per.mean(0).ravel().tolist()
    S2, H2, cost = [], [], np.zeros((K, K))
    for B in range(K):
        p, ft, r = pop.copy(), fit.copy(), copy.deepcopy(rng)
        _, rd2, bl2 = _segment(p, ft, r, B, f, fopt, stag, seg)
        S2.append(rd2[-1])
        H2.append(rd2[-1] + sum(rd2[:-1], []) + bl2 + h1)
        for C in range(K):
            q, fq, rq = p.copy(), ft.copy(), copy.deepcopy(r)
            for _ in range(seg):
                DH.generation(q, fq, C, rq, f)
            cost[B, C] = np.log10(max(float(fq.min()) - fopt, DH.FLOOR))
    return np.array(s1), np.array(h1), np.array(S2), np.array(H2), cost
