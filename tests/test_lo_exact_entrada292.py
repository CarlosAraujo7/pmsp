"""Testes de pmsp/lo_exact.py (Entrada 292): a cadeia de Markov exata do LeadingOnes com RLS_k contra uma simulacao de bits por forca bruta, a recorrencia do salto, as tabelas por
enumeracao e a otimalidade da politica miope contra a programacao dinamica completa."""
import itertools

import numpy as np

from pmsp import lo_exact as E


def _lo(bits):
    """LeadingOnes de cada linha."""
    cs = np.cumprod(bits, axis=1)
    return cs.sum(axis=1)


def test_spread_matches_explicit_geometric_jump():
    rng = np.random.default_rng(1)
    n = 14
    up = rng.random(n)
    got = E._spread(n, up)
    ref = np.zeros(n + 1)
    for i in range(n):
        # i' = min(n, i + 1 + G), P(G = g) = 2^-(g+1); P(G >= g) = 2^-g
        for g in range(0, 200):
            j = i + 1 + g
            pr = 2.0 ** (-(g + 1))
            if j >= n:
                ref[n] += up[i] * (2.0 ** (-g))  # toda a cauda
                break
            ref[j] += up[i] * pr
    assert np.allclose(got, ref, atol=1e-12)
    assert abs(got.sum() - up.sum()) < 1e-12


def test_tables_by_enumeration():
    n = 7
    for k in (1, 2, 3):
        Pimp, Pnw = E.tables(n, [k])
        for i in range(n):
            subsets = list(itertools.combinations(range(n), k))
            imp = sum(1 for S in subsets if i in S and all(p >= i for p in S))
            nw = sum(1 for S in subsets if all(p >= i for p in S))
            assert abs(Pimp[0, i] - imp / len(subsets)) < 1e-12
            assert abs(Pnw[0, i] - nw / len(subsets)) < 1e-12


def _brute(n, T, kdraw, N, seed):
    """Simulacao por forca bruta (bits explicitos) da politica: kdraw(rng, t) devolve o k de cada execucao no passo t (vetor de tamanho N)."""
    rng = np.random.default_rng(seed)
    x = (rng.random((N, n)) < 0.5).astype(np.int8)
    f = _lo(x)
    ar = np.arange(N)
    for t in range(T):
        k = kdraw(rng, t, f)
        y = x.copy()
        for kk in (1, 2, 3):
            sel = np.flatnonzero(k == kk)
            if len(sel) == 0:
                continue
            r = rng.random((len(sel), n))
            pos = np.argsort(r, axis=1)[:, :kk]
            for c in range(kk):
                y[sel, pos[:, c]] ^= 1
        fy = _lo(y)
        acc = fy > f
        x[acc] = y[acc]
        f = np.where(acc, fy, f)
    return float(100.0 * f.mean() / n), float(100.0 * f.std() / n / np.sqrt(N))


def test_forward_matches_bruteforce_fixed_and_random_and_dynamic():
    n, T, N = 10, 45, 60000
    ks = [1, 2]
    Pimp, _ = E.tables(n, ks)
    # k = 1 fixo
    ex1 = E.value(n, E.forward(n, T, Pimp, E.pol_fixed(2, n, 0)))
    m1, se1 = _brute(n, T, lambda rng, t, f: np.full(len(f), 1), N, 3)
    assert abs(ex1 - m1) < 4 * se1 + 0.05
    # k = 2 fixo
    ex2 = E.value(n, E.forward(n, T, Pimp, E.pol_fixed(2, n, 1)))
    m2, se2 = _brute(n, T, lambda rng, t, f: np.full(len(f), 2), N, 4)
    assert abs(ex2 - m2) < 4 * se2 + 0.05
    # aleatorio
    exr = E.value(n, E.forward(n, T, Pimp, E.pol_random(2, n)))
    mr, ser = _brute(n, T, lambda rng, t, f: rng.integers(1, 3, size=len(f)), N, 5)
    assert abs(exr - mr) < 4 * ser + 0.05
    # dinamico (miope): k = argmax Pimp no nivel atual
    pol = E.pol_dynamic(2, n, Pimp)
    exd = E.value(n, E.forward(n, T, Pimp, pol))
    argm = np.where(Pimp[1, :n + 1] > Pimp[0, :n + 1], 2, 1)
    md, sed = _brute(n, T, lambda rng, t, f: argm[f], N, 6)
    assert abs(exd - md) < 4 * sed + 0.05
    assert exd >= max(ex1, ex2, exr) - 1e-9


def test_myopic_policy_is_optimal_by_backward_dp():
    n, T = 12, 60
    Pimp, _ = E.tables(n, [1, 2, 3])
    K = 3
    # DP completa: W_t(i) = max_k [(1-p_k) W_{t+1}(i) + p_k sum_j pmf(i,j) W_{t+1}(j)]
    W = np.arange(n + 1, dtype=float)
    pmf = np.zeros((n + 1, n + 1))
    for i in range(n):
        for j in range(i + 1, n):
            pmf[i, j] = 2.0 ** (-(j - i))
        pmf[i, n] = 2.0 ** (-(n - 1 - i))
    pmf[n, n] = 1.0
    for t in range(T):
        nxt = pmf @ W
        cand = np.stack([(1 - Pimp[k]) * W + Pimp[k] * nxt for k in range(K)], axis=0)
        W = cand.max(axis=0)
    d0 = E.initial_distribution(n)
    v_opt = 100.0 * float((d0 * W).sum()) / n
    v_myopic = E.value(n, E.forward(n, T, Pimp, E.pol_dynamic(K, n, Pimp)))
    assert abs(v_opt - v_myopic) < 1e-8


def test_class_ladder_orders():
    n, T = 30, 300
    Pimp, _ = E.tables(n, [1, 2])
    L = E.class_ladder(n, T, [Pimp], [1.0], n_switch=13, mix_grid=11)
    assert L["dynamic_class"] >= L["switch_time"][0] - 1e-9
    assert L["dynamic_class"] >= L["mixture"][0] - 1e-9
    assert L["switch_time"][0] >= max(L["fixed"]) - 1e-9
    assert L["mixture"][0] >= max(L["fixed"]) - 1e-9
    assert abs(L["dynamic_class"] - L["dynamic_informed"]) < 1e-9
