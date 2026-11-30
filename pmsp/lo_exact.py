"""
pmsp/lo_exact.py (Entrada 292, Ciclo 57)
========================================
VERDADE EXATA do laboratorio LeadingOnes. O processo (RLS_k sobre LeadingOnes com aceitacao estrita) e' uma cadeia de Markov no nivel i (numero de uns iniciais): os bits depois do primeiro zero sao
independentes e uniformes, e uma melhora em i leva a i' = min(n, i + 1 + G), G com P(G >= g) = 2^-g. Entao os valores esperados de qualquer politica markoviana (no tempo e no nivel) saem por distribuicao
progressiva, sem simulacao.

RLS_k = troca de exatamente k posicoes distintas, sorteadas ao acaso (o texto de Lissovoi, Oliveto e Warwicker 2020 usa troca COM reposicao; as diferencas ficam nos termos de ordem menor):
  P(melhora)   = C(n-i-1, k-1) / C(n, k)   (a posicao i esta no conjunto e nenhuma posicao < i)
  P(nao-pior)  = C(n-i, k) / C(n, k)       (nenhuma das k posicoes e' um um inicial)
Fato usado: dado o sucesso, o salto G e' o mesmo para todo k; portanto a politica dinamica otima (retroalimentacao de nivel e de tempo) e' a MIOPE, argmax_k P(melhora | k, i), para qualquer horizonte,
porque o valor futuro e' monotono em i. O oraculo dinamico (V_D da escada de politicas) e' calculado assim.

HETEROGENEIDADE OCULTA (variante HET): cada execucao tem uma qualidade q oculta que multiplica P(melhora) do braco 1 (RLS_2); a politica de classe nao a conhece, o oraculo informado sim.

Unidades: o desempenho e' o nivel final i_T como PONTOS PERCENTUAIS de n (100 i_T / n).
"""
from __future__ import annotations

import numpy as np
from scipy.signal import lfilter


def tables(n: int, ks, lazy=None, q1: float = 1.0):
    """Tabelas [K, n+1] de P(melhora) e P(nao-pior) para cada braco. ks[a] = numero de posicoes trocadas; lazy[a] em (0,1] = probabilidade de o braco agir (1 = sempre; um braco
    'preguicoso' nao faz nada nas demais iteracoes e conta como nao-pior); q1 multiplica P(melhora) do braco 1 (qualidade oculta), mantendo a probabilidade de movimento neutro."""
    K = len(ks)
    Pimp = np.zeros((K, n + 1))
    Pnw = np.zeros((K, n + 1))
    i = np.arange(n)
    for a, k in enumerate(ks):
        num_imp = np.ones(n)
        for j in range(1, k):
            num_imp = num_imp * np.maximum(n - i - j, 0)
        den = 1.0
        for j in range(k):
            den *= (n - j)
        Pimp[a, :n] = k * num_imp / den
        num_nw = np.ones(n)
        for j in range(k):
            num_nw = num_nw * np.maximum(n - i - j, 0)
        Pnw[a, :n] = num_nw / den
        lz = 1.0 if lazy is None else float(lazy[a])
        if lz < 1.0:
            Pimp[a, :n] *= lz
            Pnw[a, :n] = lz * Pnw[a, :n] + (1.0 - lz)
    if q1 != 1.0 and K > 1:
        neutral = Pnw[1] - Pimp[1]
        Pimp[1] = np.minimum(1.0, Pimp[1] * q1)
        Pnw[1] = np.minimum(1.0, Pimp[1] + neutral)
    return Pimp, Pnw


def initial_distribution(n: int):
    """P(i_0 = j) = 2^-(j+1) para j < n, P(i_0 = n) = 2^-n (cadeia inicial uniforme)."""
    d = np.zeros(n + 1)
    j = np.arange(n)
    d[:n] = 2.0 ** (-(j + 1.0))
    d[n] = 2.0 ** (-float(n))
    return d


def _spread(n: int, up: np.ndarray) -> np.ndarray:
    """Distribui a massa up[i] (i < n) que sobe: i' = min(n, i + 1 + G), P(G >= g) = 2^-g. Recorrencia exata: s_j = sum_{i<j} up_i 2^-(j-i) = z[j-1] com z = filtro (0,5 / (1 - 0,5 z^-1))."""
    z = lfilter([0.5], [1.0, -0.5], up)
    new = np.zeros(n + 1)
    new[1:n] = z[:n - 1]
    new[n] = 2.0 * z[n - 1]
    return new


def forward(n: int, T: int, Pimp: np.ndarray, policy) -> np.ndarray:
    """Distribuicao do nivel apos T decisoes. policy(t) -> matriz [K, n+1] de probabilidades de escolha por nivel (cada coluna soma 1)."""
    d = initial_distribution(n)
    for t in range(T):
        pi = policy(t)
        p = (pi * Pimp).sum(axis=0)
        p[n] = 0.0
        up = d * p
        d = d - up + _spread(n, up[:n])
    return d


def value(n: int, d: np.ndarray) -> float:
    return float(100.0 * (np.arange(n + 1) * d).sum() / n)


def pol_fixed(K: int, n: int, a: int):
    m = np.zeros((K, n + 1))
    m[a, :] = 1.0
    return lambda t: m


def pol_mix(K: int, n: int, q):
    m = np.tile(np.asarray(q, float).reshape(K, 1), (1, n + 1))
    return lambda t: m


def pol_random(K: int, n: int):
    return pol_mix(K, n, np.full(K, 1.0 / K))


def pol_dynamic(K: int, n: int, Pimp: np.ndarray):
    """Politica dinamica otima: no nivel i, o braco de maior P(melhora) (empates divididos)."""
    m = np.zeros((K, n + 1))
    mx = Pimp.max(axis=0)
    for a in range(K):
        m[a] = (Pimp[a] >= mx - 1e-15).astype(float)
    m = m / m.sum(axis=0, keepdims=True)
    return lambda t: m


def pol_switch_time(K: int, n: int, a1: int, a2: int, s: int):
    m1 = np.zeros((K, n + 1)); m1[a1, :] = 1.0
    m2 = np.zeros((K, n + 1)); m2[a2, :] = 1.0
    return lambda t: (m1 if t < s else m2)


def class_ladder(n: int, T: int, Pimp_list, weights, n_switch: int = 41, mix_grid: int = 21):
    """Escada de classes de politica para uma populacao de execucoes (lista de tabelas Pimp, uma por valor da qualidade oculta, com pesos). Devolve os valores EXATOS (pontos percentuais de n)
    das politicas de CLASSE (nao conhecem a qualidade oculta): braco fixo (cada um), aleatorio, melhor mistura estacionaria (K = 2), melhor cronograma de uma troca no tempo (K = 2), e do
    ORACULO DINAMICO de classe (retroalimentacao de nivel, SEM conhecer a qualidade: usa os Pimp medios) e do ORACULO INFORMADO (conhece a qualidade e o nivel)."""
    K = Pimp_list[0].shape[0]
    w = np.asarray(weights, float)
    w = w / w.sum()

    def avg(policy_fn):
        return float(sum(wi * value(n, forward(n, T, P, policy_fn)) for wi, P in zip(w, Pimp_list)))

    out = {"fixed": [avg(pol_fixed(K, n, a)) for a in range(K)], "random": avg(pol_random(K, n))}
    Pbar = sum(wi * P for wi, P in zip(w, Pimp_list))
    out["dynamic_class"] = avg(pol_dynamic(K, n, Pbar))
    out["dynamic_informed"] = float(sum(wi * value(n, forward(n, T, P, pol_dynamic(K, n, P))) for wi, P in zip(w, Pimp_list)))
    if K == 2:
        best = (-1.0, None)
        for q in np.linspace(0.0, 1.0, mix_grid):
            v = avg(pol_mix(K, n, [q, 1.0 - q]))
            if v > best[0]:
                best = (v, float(q))
        out["mixture"] = best
        best = (-1.0, None)
        for a1, a2 in [(0, 1), (1, 0)]:
            for s in np.unique(np.linspace(0, T, n_switch).astype(int)):
                v = avg(pol_switch_time(K, n, a1, a2, int(s)))
                if v > best[0]:
                    best = (v, (a1, a2, int(s)))
        out["switch_time"] = best
    return out
