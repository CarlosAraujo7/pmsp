"""
pmsp/de_pc_dist.py (Entrada 294c, Ciclo 59: controle do espaco de acoes)
========================================================================
CONTROLE DA DISTRIBUICAO ESTATICA. Na Entrada 294 os competidores offline (par validado, mistura, cronograma) vivem numa grade de 12 pares (F, CR) FIXOS, enquanto JADE e SHADE amostram F ~ Cauchy e CR ~ Normal POR INDIVIDUO: o espaco de
acoes deles e' mais rico, e a vantagem do SHADE pode ser DIVERSIDADE de parametros e nao aprendizado. `StaticDist(muF, muCR)` e' o mesmo amostrador SEM adaptacao: a cada alvo e geracao, CR ~ N(muCR; 0,1) em [0, 1] e F ~ Cauchy(muF; 0,1)
(sorteado de novo se <= 0, 1 se > 1), com os centros FIXOS (identico a JADE com c = 0 e centros arbitrarios; tests/test_de_pc_dist_entrada294c.py). O competidor offline `val_dist` e' o centro, entre os 12 da grade, de melhor desempenho
no ajuste de cada funcao.
"""
from __future__ import annotations

import numpy as np

from . import de_pc as PC


class StaticDist:
    def __init__(self, muF, muCR):
        self.muF, self.muCR = float(muF), float(muCR)

    def params(self, t, pop, fit, rng):
        n = len(pop)
        CR = np.clip(rng.normal(self.muCR, 0.1, n), 0.0, 1.0)
        F = PC._cauchy_f(np.full(n, self.muF), rng)
        return F, CR

    def update(self, t, F, CR, succ, rep, delta):
        pass
