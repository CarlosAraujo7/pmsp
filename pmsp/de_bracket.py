"""
pmsp/de_bracket.py (Entrada 301, Ciclo 64: potencial de dois lados no DE)
========================================================================
LIMITE SUPERIOR DO POTENCIAL na selecao de estrategias do DE/BBOB (hospedeiro congelado pmsp/de_host.py), pedido pela terceira revisao cega: ate' aqui o potencial pratico era so' um limite INFERIOR (melhor
estrategia por instancia com validacao cruzada e uma troca), e um limite inferior baixo nao prova que nao ha' nada a ganhar.

Familia de politicas de DOIS SEGMENTOS: a estrategia A nas geracoes 0..s-1 e a estrategia B nas geracoes s..T-1 (A, B em 0..4; s = 500). Para cada execucao (funcao, instancia, semente):
  1. a populacao inicial e o gerador sao os do hospedeiro (mesma semente); para cada A o primeiro segmento roda de uma COPIA do estado inicial (numeros aleatorios comuns: o gerador copiado continua o mesmo fluxo);
  2. no instante s o estado de cada A e' BIFURCADO e as cinco continuacoes B rodam de copias dele.
  Resultado: lg[A, B] = log10 do erro final (piso 1e-8) das 25 politicas de dois segmentos, todas na MESMA execucao. lg[A, A] e' exatamente a execucao com a estrategia A fixa (o fluxo do gerador e' o mesmo).
Qualquer politica da familia, inclusive ADAPTATIVA (que escolhe B depois de ver o primeiro segmento, ou A por qualquer regra), obtem nesta execucao um dos 25 valores; logo o minimo por execucao, min_{A,B} lg[A, B],
e' um LIMITE SUPERIOR (em ganho) do que qualquer politica de dois segmentos alcanca, e a diferenca para a politica validada por funcao e' um limite superior do potencial dessa familia (inclui o ruido de execucao:
e' folgado por construcao). Junto com as caracteristicas de estado no instante s (as mesmas da sonda da Entrada 297, sem f_opt) permite treinar uma politica OFFLINE COM REALIMENTACAO DE ESTADO (escolhe B pelo estado
apos o primeiro segmento) e avalia-la nas mesmas execucoes.
"""
from __future__ import annotations

import copy

import numpy as np

from . import de_host as DH
from . import de_probe as DP

NP, D, T, S = 100, 10, 1000, 500
NS = DH.NSTRAT


def bracket_run(fun, inst, seed, T=T, s=S, problem=None, NP=NP, D=D):
    """Uma execucao: dict(fun, inst, seed, lg[A][B] como lgAB, e as caracteristicas de estado em s para cada A: fA_<nome>)."""
    f, fopt = problem if problem is not None else DH.bbob(fun, inst)
    rng = np.random.default_rng(seed)
    pop0 = rng.uniform(DH.LOW, DH.HIGH, size=(NP, D))
    fit0 = np.asarray(f(pop0), dtype=float)
    best0, med0 = float(fit0.min()), float(np.median(fit0))
    div0 = float(pop0.std(axis=0).mean() / DH.STD0)
    row = dict(fun=fun, inst=inst, seed=seed)
    for A in range(NS):
        p, ft, r = pop0.copy(), fit0.copy(), copy.deepcopy(rng)
        ra, bests = [], []
        for _ in range(s):
            ra.append(DH.generation(p, ft, A, r, f))
            bests.append(float(ft.min()))
        x = DP.features(np.full(s, A), ra, best0, med0, div0, float(ft.min()), float(np.median(ft)), float(p.std(axis=0).mean() / DH.STD0), bests, mix=False)
        for name, v in zip(DP.FEATS_FIX, x):
            row[f"f{A}_{name}"] = v
        for B in range(NS):
            p2, f2, r2 = p.copy(), ft.copy(), copy.deepcopy(r)
            for _ in range(T - s):
                DH.generation(p2, f2, B, r2, f)
            row[f"lg{A}{B}"] = float(np.log10(max(float(f2.min()) - fopt, DH.FLOOR)))
    return row


def lg_matrix(row):
    return np.array([[row[f"lg{A}{B}"] for B in range(NS)] for A in range(NS)])
