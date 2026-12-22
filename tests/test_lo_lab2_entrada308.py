"""tests/test_lo_lab2_entrada308.py: o KG por tabelas reproduz o KG multiplicativo; o EM livre de forma recupera a mistura multiplicativa; limites."""
import numpy as np

from pmsp import lo_lab2 as L2
from pmsp import lo_misspec as MS
from pmsp import lo_plugin as PL

QV = np.array([0.3, 1.0, 3.0])
QP = np.full(3, 1 / 3)


def test_tab_kg_reproduces_multiplicative_kg():
    n, T, nrep = 30, 300, 2000
    P1q, P2q = MS.truth_tables(n, "mult", tuple(QV))
    a2, s2, a1, s1 = MS.sim_explore_runs_gen(n, T, P1q, P2q, QP, 200, 11)
    P1m, f, qhat = PL.estimate(a2, s2, a1, s1)
    qa, w = PL.atoms(qhat, 3)
    M1 = np.ascontiguousarray(np.tile(P1m, (3, 1)))
    M2 = np.ascontiguousarray(np.minimum(1.0, qa[:, None] * f[None, :]))
    for agent in (0, 2):
        ref, r1 = MS.sim_learner_gen(n, T, P1q, P2q, QP, np.ascontiguousarray(P1m), np.ascontiguousarray(f), qa.copy(), np.log(w), agent, nrep, 5_000_000)
        new, n1 = L2.sim_learner_tab(n, T, P1q, P2q, QP, M1, M2, np.log(w), agent, nrep, 5_000_000)
        same = np.mean(ref == new)
        assert same >= 0.995, (agent, same)                  # identical runs up to floating-point ties
        assert abs(ref.mean() - new.mean()) < 0.05


def test_em_recovers_the_multiplicative_mixture():
    n, T = 50, 1200
    P1q, P2q = MS.truth_tables(n, "mult", tuple(QV))
    a1, s1, a2, s2 = L2.sim_explore_runs_full(n, T, P1q, P2q, QP, 1500, 21)
    fit = L2.em_fit(a1, s1, a2, s2, n, K=3, nbins=5)
    assert np.all(fit["M1"][:, :n] > 0) and np.all(fit["M2"][:, :n] < 1)
    assert abs(fit["w"].sum() - 1) < 1e-9
    g2 = np.sort(fit["g2"][:, 1:4].mean(1))                 # middle bins (the first and last saturate or have few data)
    ratio = g2 / g2[1]
    assert 0.15 < ratio[0] < 0.6 and 1.8 < ratio[2] < 5.0, ratio
    g1 = fit["g1"][:, 1:4]
    assert np.all(np.abs(g1 / g1.mean() - 1) < 0.25)       # RLS_1 does not depend on q under the multiplicative truth


def test_explore_full_matches_pooled_counts_and_bounds():
    n, T = 20, 200
    P1q, P2q = MS.truth_tables(n, "shape", tuple(QV))
    a1, s1, a2, s2 = L2.sim_explore_runs_full(n, T, P1q, P2q, QP, 100, 3)
    b2, c2, b1, c1 = MS.sim_explore_runs_gen(n, T, P1q, P2q, QP, 100, 3)
    assert np.array_equal(a2, b2) and np.array_equal(s2, c2)
    assert np.array_equal(a1.sum(0), b1) and np.array_equal(s1.sum(0), c1)
    fit = L2.em_fit(a1, s1, a2, s2, n, K=3, nbins=4, iters=10, n_random=1)
    fin, _ = L2.sim_learner_tab(n, T, P1q, P2q, QP, fit["M1"], fit["M2"], np.log(fit["w"]), 0, 200, 9)
    assert fin.min() >= 0 and fin.max() <= 100
