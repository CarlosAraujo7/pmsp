"""
pmsp/lo_ti_cert.py (Entrada 306, Ciclo 69: certificacao do degrau (t, i) do laboratorio)
=======================================================================================
O degrau (t, i) da escada (pmsp/lo_ti.py) e' encontrado por subida de gradiente projetada, logo e' um LIMITE INFERIOR da melhor politica em blocos; a camada do historico B* - (t, i) herda essa folga
(critica da quinta revisao cega, 2026-12-21). Este modulo da' duas verificacoes:

1. ENUMERACAO EXATA em celulas minusculas. Com blocos, a mesma entrada pi[b, i] e' usada em varios passos, logo J nao e' multilinear e o otimo pode ser interior. Enumeramos todas as politicas
   DETERMINISTICAS (vertices), amostramos politicas randomizadas e subimos o gradiente tambem a partir do melhor vertice; a referencia e' o maximo dessas tres. Pergunta: a subida de gradiente a partir
   dos pontos iniciais do laboratorio chega a essa referencia?
2. REINICIOS nas celulas reais: novos pontos iniciais (constante 0,5 e aleatorios) e mais iteracoes; a continuacao a partir da politica guardada (n = 200, 400).

Uso: experiment/run_cycle69_ti_cert_entrada306.py
"""
from __future__ import annotations

import itertools

import numpy as np
from scipy.signal import lfilter

from . import lo_exact as LX
from . import lo_ti as TI


def batch_value(n, T, tabs, w, pis, bt):
    """Valor de P politicas de uma vez: pis [P, nblocks, n+1] -> J [P]."""
    P = pis.shape[0]
    V = 100.0 * np.arange(n + 1) / n
    J = np.zeros(P)
    d0 = LX.initial_distribution(n)
    for (P0, P1), wq in zip(tabs, w):
        d = np.repeat(d0[None, :], P, axis=0)
        for t in range(T):
            row = pis[:, bt[t], :]
            p = (1.0 - row) * P0[None, :] + row * P1[None, :]
            p[:, n] = 0.0
            up = d * p
            z = lfilter([0.5], [1.0, -0.5], up[:, :n], axis=1)
            new = np.zeros_like(d)
            new[:, 1:n] = z[:, :n - 1]
            new[:, n] = 2.0 * z[:, n - 1]
            d = d - up + new
        J += wq * (d @ V)
    return J


def enumerate_vertices(n, T, qvals, qprob, nblocks, chunk=4096):
    """Melhor politica deterministica pi[b, i] em {0, 1} (i = 0..n-1; o nivel n e' absorvente). Devolve (J*, pi*)."""
    tabs = TI.tables_q(n, qvals)
    bt = TI.block_of(T, nblocks)
    m = nblocks * n
    best, bestpi = -np.inf, None
    allbits = np.array(list(itertools.product((0.0, 1.0), repeat=m)))
    for s in range(0, len(allbits), chunk):
        bits = allbits[s:s + chunk]
        pis = np.zeros((len(bits), nblocks, n + 1))
        pis[:, :, :n] = bits.reshape(len(bits), nblocks, n)
        J = batch_value(n, T, tabs, qprob, pis, bt)
        k = int(np.argmax(J))
        if J[k] > best:
            best, bestpi = float(J[k]), pis[k].copy()
    return best, bestpi


def sample_random(n, T, qvals, qprob, nblocks, nsamp, seed):
    """Melhor de nsamp politicas randomizadas uniformes em [0, 1]^(nblocks x n) (verifica se o interior supera os vertices)."""
    tabs = TI.tables_q(n, qvals)
    bt = TI.block_of(T, nblocks)
    rng = np.random.default_rng(seed)
    pis = np.zeros((nsamp, nblocks, n + 1))
    pis[:, :, :n] = rng.random((nsamp, nblocks, n))
    J = batch_value(n, T, tabs, qprob, pis, bt)
    return float(J.max())


def ascend_like_lo_ti(n, T, qvals, qprob, nblocks, iters=300):
    """A subida de gradiente do lo_ti a partir dos pontos iniciais usados no laboratorio (miope da media das classes) e dos dois cronogramas constantes (so' RLS_1, so' RLS_2)."""
    tabs = TI.tables_q(n, qvals)
    starts = {"class_myopic": TI.start_class_myopic(n, nblocks, qvals, qprob),
              "all_rls1": np.zeros((nblocks, n + 1)), "all_rls2": np.ones((nblocks, n + 1))}
    out = {}
    for name, p0 in starts.items():
        J, pib, hist = TI.ascend(n, T, tabs, qprob, p0, nblocks, iters=iters)
        out[name] = float(J)
    return out
