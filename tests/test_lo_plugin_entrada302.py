"""Testes da Entrada 302: contagens por execucao coerentes com lo_ctx.sim_explore, estimacao plug-in que recupera o fator multiplicativo e atomos da prior empirica."""
import numpy as np

from pmsp import lo_ctx as LC
from pmsp import lo_exact as LX
from pmsp import lo_plugin as PL

QV = np.array([0.3, 1.0, 3.0])
QP = np.full(3, 1 / 3)


def tables(n):
    Pimp, _ = LX.tables(n, [1, 2])
    return np.ascontiguousarray(Pimp[0]), np.ascontiguousarray(Pimp[1])


def test_per_run_counts_aggregate_to_the_explore_counts_of_lo_ctx():
    n, T = 30, 300
    P1, P2 = tables(n)
    a2, s2, a1, s1 = PL.sim_explore_runs(n, T, P1, P2, QV, QP, 50, 300_000_000)
    att, suc = LC.sim_explore(n, T, P1, P2, QV, QP, 50, 300_000_000)
    assert np.allclose(a2.sum(0), att[1]) and np.allclose(s2.sum(0), suc[1]) and np.allclose(a1, att[0]) and np.allclose(s1, suc[0])


def test_estimation_recovers_three_quality_groups_and_the_rls1_table():
    n, T = 60, 1500
    P1, P2 = tables(n)
    a2, s2, a1, s1 = PL.sim_explore_runs(n, T, P1, P2, QV, QP, 600, 123_000_000)
    P1m, f, q = PL.estimate(a2, s2, a1, s1)
    assert np.abs(P1m[:20] - P1[:20]).max() < 0.03
    qa, w = PL.atoms(q, 5)
    assert np.isclose(w.sum(), 1.0) and qa[0] < 0.6 and qa[-1] > 2.0 and 0.6 < qa[2] < 1.6


def test_plugin_tabs_with_true_inputs_equal_the_true_tables():
    n = 40
    P1, P2 = tables(n)
    tabs = PL.plugin_tabs(P1, P2, QV)
    for (a, b), q in zip(tabs, QV):
        Pimp, _ = LX.tables(n, (1, 2), q1=float(q))
        assert np.allclose(a, Pimp[0]) and np.allclose(b, Pimp[1])
