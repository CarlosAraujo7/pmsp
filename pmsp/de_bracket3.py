"""
pmsp/de_bracket3.py (Entrada 313, camada C3 do plano da sexta revisao cega)
==========================================================================
Limite superior do potencial de politicas de TRES segmentos no DE/BBOB em D = 20 com orcamento apertado. Hospedeiro congelado
pmsp/de_host.py (5 estrategias, F = 0.5, CR = 0.9), NP = 100, T = 600 geracoes (60.100 avaliacoes = ~3000 D, contra 10^4 D nas
Entradas 289-306, para que menos funcoes cheguem ao piso de erro), cortes nas geracoes 200 e 400.
Para cada execucao (funcao, instancia, semente): a populacao inicial e o gerador sao os da semente; o primeiro segmento roda para
cada A de uma copia do estado inicial (numeros aleatorios comuns), o estado e' bifurcado no corte 200 para cada B e de novo no corte
400 para cada C. Resultado: lg[A, B, C] = log10 do erro final (piso 1e-8) das 125 politicas, todas na mesma execucao;
lg[A, A, A] e' a estrategia A fixa. Qualquer politica de tres segmentos, adaptativa ou nao, obtem um dos 125 valores nesta execucao.
"""
from __future__ import annotations

import copy

import numpy as np

from . import de_host as DH

NP, D, T, CUTS = 100, 20, 600, (200, 400)
NS = DH.NSTRAT


def _seg(p, ft, r, a, f, g):
    for _ in range(g):
        DH.generation(p, ft, a, r, f)


def bracket3_run(fun, inst, seed, NP=NP, D=D, T=T, cuts=CUTS):
    f, fopt = DH.bbob(fun, inst)
    rng = np.random.default_rng(seed)
    pop0 = rng.uniform(DH.LOW, DH.HIGH, size=(NP, D))
    fit0 = np.asarray(f(pop0), dtype=float)
    s1, s2 = cuts
    row = dict(fun=fun, inst=inst, seed=seed)
    for A in range(NS):
        pA, fA, rA = pop0.copy(), fit0.copy(), copy.deepcopy(rng)
        _seg(pA, fA, rA, A, f, s1)
        row[f"lg{A}"] = float(np.log10(max(float(fA.min()) - fopt, DH.FLOOR)))
        for B in range(NS):
            pB, fB, rB = pA.copy(), fA.copy(), copy.deepcopy(rA)
            _seg(pB, fB, rB, B, f, s2 - s1)
            row[f"lg{A}{B}"] = float(np.log10(max(float(fB.min()) - fopt, DH.FLOOR)))
            for C in range(NS):
                pC, fC, rC = pB.copy(), fB.copy(), copy.deepcopy(rB)
                _seg(pC, fC, rC, C, f, T - s2)
                row[f"lg{A}{B}{C}"] = float(np.log10(max(float(fC.min()) - fopt, DH.FLOOR)))
    return row


def cube(row):
    return np.array([[[row[f"lg{A}{B}{C}"] for C in range(NS)] for B in range(NS)] for A in range(NS)])
