"""Testes da Entrada 307 (verdade generica; com a verdade multiplicativa tudo reproduz os simuladores das Entradas 303-305)."""
import numpy as np

from pmsp import lo_bamdp as BA
from pmsp import lo_horizon as LH
from pmsp import lo_matched as LM
from pmsp import lo_misspec as MS
from pmsp import lo_plugin as PL
from pmsp import lo_exact as LX
from pmsp import lo_ti as TI

QV = np.array([0.3, 1.0, 3.0]); QP = np.array([1 / 3, 1 / 3, 1 / 3])
n, T = 30, 300


def host():
    Pimp, _ = LX.tables(n, (1, 2))
    return np.ascontiguousarray(Pimp[0]), np.ascontiguousarray(Pimp[1])


def test_mult_truth_reproduces_explore_and_learners():
    P1, P2 = host()
    P1q, P2q = MS.truth_tables(n, "mult")
    a = PL.sim_explore_runs(n, T, P1, P2, QV, QP, 50, 123)
    b = MS.sim_explore_runs_gen(n, T, P1q, P2q, QP, 50, 123)
    for x, y in zip(a, b):
        assert np.array_equal(x, y)
    P1m, f, qhat = PL.estimate(*a, min_att=20)
    qa, w = PL.atoms(qhat, 3)
    for agent in (0, 2):
        r1 = LH.sim_horizon(n, T, P1, P2, QV, QP, np.ascontiguousarray(P1m), np.ascontiguousarray(f), qa, np.log(w), agent, 200, 77)
        r2 = MS.sim_learner_gen(n, T, P1q, P2q, QP, np.ascontiguousarray(P1m), np.ascontiguousarray(f), qa, np.log(w), agent, 200, 77)
        assert np.array_equal(r1[0], r2[0]) and np.array_equal(r1[1], r2[1])


def test_mult_truth_reproduces_policy_bits():
    P1, P2 = host()
    P1q, P2q = MS.truth_tables(n, "mult")
    G = 12
    v, bits = LM.bayes_fit_policy(n, T, P1, P2, QV, QP, G=G)
    lut = LM.grid_lut(G)
    Pqh = np.ascontiguousarray(np.minimum(1.0, QV[:, None] * P2[None, :]))
    r1 = LM.sim_policy_bits(n, T, P1, P2, QV, QP, Pqh, np.log(QP), bits, lut, G, 200, 5)
    r2 = MS.sim_policy_bits_gen(n, T, P1q, P2q, QP, Pqh, np.log(QP), bits, lut, G, 200, 5)
    assert np.array_equal(r1[0], r2[0])


def test_generic_bamdp_equals_lo_bamdp_under_mult_and_bounds():
    P1q, P2q = MS.truth_tables(n, "mult")
    a = BA.bayes_optimal_value(n, T, QV, QP, G=12)
    b = MS.bayes_optimal_value_tables(n, T, P1q, P2q, QP, G=12)
    assert abs(a - b) < 1e-9
    for kind in ("both", "shape", "add"):
        P1q, P2q = MS.truth_tables(n, kind)
        bs = MS.bayes_optimal_value_tables(n, T, P1q, P2q, QP, G=12)
        o = MS.oracle_value(n, T, P1q, P2q, QP)
        tabs = MS.tabs_of(P1q, P2q)
        p0 = MS.start_mean_myopic(n, 5, P1q, P2q, QP)
        ti = TI.ascend(n, T, tabs, QP, p0, 5, iters=40)[0]
        assert ti <= bs + 0.05 and bs <= o + 0.05, (kind, ti, bs, o)


def test_oracle_single_atom_equals_bamdp_vertex():
    P1q, P2q = MS.truth_tables(n, "both")
    for z in range(3):
        w = np.zeros(3); w[z] = 1.0
        assert abs(MS.bayes_optimal_value_tables(n, T, P1q, P2q, w, G=12) - MS.oracle_value(n, T, P1q[z:z+1], P2q[z:z+1], np.array([1.0]))) < 1e-9


def test_truths_are_valid_probabilities_and_differ():
    for kind in ("mult", "both", "shape", "add"):
        P1q, P2q = MS.truth_tables(n, kind)
        assert P1q.min() >= 0 and P1q.max() <= 1 and P2q.min() >= 0 and P2q.max() <= 1
    m1, m2 = MS.truth_tables(n, "mult")
    s1, s2 = MS.truth_tables(n, "shape")
    assert not np.allclose(m2, s2)


def test_runner_small(tmp_path, monkeypatch):
    import json
    import experiment.run_cycle70_misspec_entrada307 as M
    monkeypatch.setattr(M, "R", tmp_path)
    monkeypatch.setattr(M, "CELLS", {"S": (30, 300)})
    monkeypatch.setattr(M, "N_TUNE", 60)
    monkeypatch.setattr(M, "NREP", 200)
    monkeypatch.setattr(M, "ITERS", 20)
    monkeypatch.setattr(M, "NBLOCKS", 5)
    monkeypatch.setattr(M, "G", 12)
    monkeypatch.setattr(M, "SEED_TEST", 7_000_000)
    monkeypatch.setattr(M, "SEED_TUNE", 7_100_000)
    M.task(("shape", "S"))
    d = json.loads((tmp_path / "entrada307_shape_S.json").read_text())
    assert d["ti"] <= d["bstar"] + 0.05 <= d["oracle"] + 0.1
    assert d["plugin"] <= d["ti"] + 1e-6
    for k in ("kg_fit3_mean", "my_fit3_mean", "kg_fit5_mean", "bstar_fit3_mean"):
        assert 0 <= d[k] <= 100
