"""
pmsp/lo_ladder.py (Entrada 318, camada B da oitava revisao): a ESCADA DE MEMORIA do laboratorio LeadingOnes com qualidade oculta.
Para uma estatistica phi da historia, V(phi) e' o melhor valor das politicas que so' veem phi:
  V(t)    cronograma livre em blocos de tempo (acao, possivelmente aleatorizada, so' funcao do bloco);
  V(i)    politica so' de nivel (estacionaria);
  V(t,i)  politica de tempo e nivel em blocos;
  B*, O   Bayes-otima (historia inteira) e oraculo (conhece q), ja' calculadas nas Entradas 300 e 306.
V(t,i) - V(i) e' o valor de identificar q implicitamente pelo tempo (com q conhecido e' zero, pela proposicao da miopia); B* - V(t,i) e' o valor da memoria explicita.
Valores exatos (distribuicao progressiva, nucleos numba de pmsp/lo_drift com troca nula); as politicas vem de subida de gradiente projetada (limites inferiores do melhor de cada classe).
"""
from __future__ import annotations

import numpy as np

from . import lo_drift as DR
from . import lo_ti as TI


def arrays(n, qvals):
    tabs = TI.tables_q(n, qvals)
    return np.stack([t[0] for t in tabs]), np.stack([t[1] for t in tabs])


def ctx(n, T, qvals, qprob, nblocks):
    P1, P2 = arrays(n, qvals)
    K = np.eye(len(qvals))
    D0 = np.ascontiguousarray(DR._init(n, np.asarray(qprob, float)))
    return P1, P2, K, D0, TI.block_of(T, nblocks).astype(np.int64)


def value(n, T, C, pib):
    P1, P2, K, D0, bt = C
    return float(DR.value_only_drift_nb(n, T, P1, P2, D0, K, np.ascontiguousarray(pib, float), bt))


def ascend(n, T, C, pib0, tie_levels=False, iters=300, tol=1e-6, ckpt=1000):
    """Subida de gradiente projetada. tie_levels=True restringe a politica a ser constante no nivel (cronograma livre): o gradiente e' somado nos niveis."""
    P1, P2, K, D0, bt = C
    pib = np.clip(np.array(pib0, float), 0.0, 1.0)
    J, G = DR.value_and_grad_drift_nb(n, T, P1, P2, D0, K, pib, bt, ckpt)
    eta, it = 0.5, 0
    for it in range(1, iters + 1):
        if tie_levels:
            G = np.repeat(G.sum(axis=1, keepdims=True), n + 1, axis=1)
        g = G / (np.abs(G).max() + 1e-300)
        Jn = -np.inf
        while eta >= 1e-9:
            new = np.clip(pib + eta * g, 0.0, 1.0)
            Jn = value(n, T, C, new)
            if Jn > J + 1e-12:
                break
            eta *= 0.5
        if eta < 1e-9:
            break
        gain, pib = Jn - J, new
        eta = min(1.5 * eta, 1.0)
        J, G = DR.value_and_grad_drift_nb(n, T, P1, P2, D0, K, pib, bt, ckpt)
        if gain < tol:
            break
    return float(J), pib, it


def threshold_scan(n, T, C1, step=1):
    """Politicas de limiar no nivel: RLS_2 para i < th, RLS_1 depois (C1 = contexto com um bloco). Devolve (melhor valor, th)."""
    lev = np.arange(n + 1)
    vals = [(value(n, T, C1, (lev < th).astype(float)[None, :]), th) for th in range(0, n + 1, step)]
    return max(vals)


def switch_scan(n, T, C, nblocks):
    """Cronogramas de uma troca no limite dos blocos: RLS_2 e depois RLS_1. Devolve (melhor valor, blocos com RLS_2)."""
    vals = []
    for k in range(nblocks + 1):
        pib = np.zeros((nblocks, n + 1))
        pib[:k] = 1.0
        vals.append((value(n, T, C, pib), k))
    return max(vals)


def refine(pib, factor):
    return np.repeat(pib, factor, axis=0)
