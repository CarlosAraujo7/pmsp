"""Testes do aprendiz com estrutura (pmsp/lo_bayes.py, Entrada 295): pareamento exato com o hospedeiro congelado, o caso degenerado, a posteriori, a ordem entre os niveis e as previas."""
import numpy as np

from pmsp import lo_bayes as LB
from pmsp import lo_exact as E
from pmsp import lo_host as H


def setup(n, qvals):
    Pimp, Pnw = E.tables(n, [1, 2])
    qv = np.asarray(qvals, float)
    qp = np.full(len(qv), 1.0 / len(qv))
    Pclass = sum(E.tables(n, [1, 2], q1=q)[0] for q in qv) / len(qv)
    return Pimp, Pnw, Pclass, qv, qp


def frozen(n, T, agent, hp, qv, qp, nrep, seed0):
    Pimp, Pnw, Pclass, _, _ = setup(n, qv)
    return H.sim_runs(n, T, 2, Pimp, Pnw, Pclass, qv, qp, H.NAMES[agent], np.asarray(hp, float), 0, nrep, seed0)[0]


def mine(n, T, agent, arm, qv, qp, nrep, seed0, prior="ideal", probe=0):
    Pimp, _, _, _, _ = setup(n, qv)
    qg, lp = LB.priors(prior, qv, qp) if len(qv) == 3 else (np.asarray(qv, float), np.zeros(len(qv)))
    return LB.sim_bayes(n, T, np.ascontiguousarray(Pimp[0]), np.ascontiguousarray(Pimp[1]), qv, qp, qg, lp, LB.AGENTS[agent], arm, probe, nrep, seed0)


def test_fixed_arms_and_the_informed_oracle_reproduce_the_frozen_host_run_by_run():
    n, T, nrep, seed0 = 40, 800, 300, 5_000_000
    qv = (0.3, 1.0, 3.0)
    qvals = np.asarray(qv, float)
    qp = np.full(3, 1.0 / 3.0)
    for arm in (0, 1):
        f = frozen(n, T, "fixed", [arm, 0, 0, 0, 0, 0], qvals, qp, nrep, seed0)
        m = mine(n, T, "fixed", arm, qvals, qp, nrep, seed0)[0]
        assert np.array_equal(f, m), f"fixed arm {arm} differs from the frozen host"
    f = frozen(n, T, "oracle_inf", [0] * 6, qvals, qp, nrep, seed0)
    m = mine(n, T, "oracle", 0, qvals, qp, nrep, seed0)[0]
    assert np.array_equal(f, m)                     # same q, same initial level, same environment stream: identical levels


def test_degenerate_prior_in_a_homogeneous_cell_equals_the_oracle():
    n, T = 50, 1500
    qv = np.array([1.0])
    qp = np.array([1.0])
    Pimp, _, _, _, _ = setup(n, qv)
    P1, P2 = np.ascontiguousarray(Pimp[0]), np.ascontiguousarray(Pimp[1])
    o = LB.sim_bayes(n, T, P1, P2, qv, qp, qv.copy(), np.zeros(1), LB.AGENTS["oracle"], 0, 0, 400, 123)[0]
    b = LB.sim_bayes(n, T, P1, P2, qv, qp, qv.copy(), np.zeros(1), LB.AGENTS["myopic"], 0, 0, 400, 123)[0]
    assert np.array_equal(o, b)                     # a point-mass posterior reproduces the myopic optimum, and the myopic learner draws nothing in the selection


def test_posterior_concentrates_on_the_true_quality_when_the_informative_arm_is_used():
    n, T = 100, 4000
    qv = np.array([3.0])
    qp = np.array([1.0])
    Pimp, _, _, _, _ = setup(n, qv)
    qg = np.array([0.3, 1.0, 3.0])
    out = LB.sim_bayes(n, T, np.ascontiguousarray(Pimp[0]), np.ascontiguousarray(Pimp[1]), qv, qp, qg, np.log(np.full(3, 1.0 / 3.0)), LB.AGENTS["myopic"], 0, 0, 300, 7)
    assert out[3].mean() > 0.9                     # the learner keeps using RLS_2 (the better arm for q = 3 up to level ~ 83) and learns q


def test_levels_are_ordered_random_below_bayes_below_oracle_and_runs_are_reproducible():
    n, T, nrep = 100, 4000, 3000
    qv = np.array([0.3, 1.0, 3.0])
    qp = np.full(3, 1.0 / 3.0)
    Pimp, _, _, _, _ = setup(n, qv)
    P1, P2 = np.ascontiguousarray(Pimp[0]), np.ascontiguousarray(Pimp[1])
    qg, lp = LB.priors("ideal", qv, qp)
    rnd = frozen(n, T, "rand", [0] * 6, qv, qp, nrep, 9_100_000)
    orc = mine(n, T, "oracle", 0, qv, qp, nrep, 9_100_000)[0]
    my = LB.sim_bayes(n, T, P1, P2, qv, qp, qg, lp, LB.AGENTS["myopic"], 0, 0, nrep, 9_100_000)[0]
    th = LB.sim_bayes(n, T, P1, P2, qv, qp, qg, lp, LB.AGENTS["thompson"], 0, 0, nrep, 9_100_000)[0]
    assert rnd.mean() + 5.0 < my.mean() < orc.mean() and rnd.mean() + 5.0 < th.mean() < orc.mean()
    my2 = LB.sim_bayes(n, T, P1, P2, qv, qp, qg, lp, LB.AGENTS["myopic"], 0, 0, nrep, 9_100_000)[0]
    assert np.array_equal(my, my2)


def test_priors():
    qv = np.array([0.3, 1.0, 3.0])
    qp = np.full(3, 1.0 / 3.0)
    g, lp = LB.priors("ideal", qv, qp)
    assert np.allclose(g, qv) and abs(np.exp(lp).sum() - 1.0) < 1e-12
    g, lp = LB.priors("misspec", qv, qp)
    assert np.allclose(np.exp(lp), [0.6, 0.3, 0.1]) and np.allclose(g, qv)
    g, lp = LB.priors("fine", qv, qp)
    assert len(g) == 41 and abs(g[0] - 0.1) < 1e-12 and abs(g[-1] - 10.0) < 1e-9 and abs(np.exp(lp).sum() - 1.0) < 1e-12
    assert min(abs(g - 0.3)) > 0.01 and min(abs(g - 3.0)) > 0.1       # the true values are NOT on the grid
