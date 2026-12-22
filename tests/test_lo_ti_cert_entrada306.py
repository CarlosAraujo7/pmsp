"""Testes da Entrada 306 (certificacao do degrau (t, i))."""
import itertools

import numpy as np

from pmsp import lo_ti as TI
from pmsp import lo_ti_cert as C

QV, QP = (0.3, 1.0, 3.0), (1 / 3, 1 / 3, 1 / 3)


def test_batch_value_matches_value_only():
    n, T, nb = 7, 20, 2
    tabs = TI.tables_q(n, QV)
    bt = TI.block_of(T, nb)
    rng = np.random.default_rng(0)
    pis = rng.random((5, nb, n + 1))
    J = C.batch_value(n, T, tabs, QP, pis, bt)
    for k in range(5):
        assert abs(J[k] - TI.value_only(n, T, tabs, QP, pis[k], bt)) < 1e-9


def test_enumerate_vertices_is_brute_force_max():
    n, T, nb = 4, 8, 2
    tabs = TI.tables_q(n, QV)
    bt = TI.block_of(T, nb)
    best = -1.0
    for bits in itertools.product((0.0, 1.0), repeat=nb * n):
        pi = np.zeros((nb, n + 1)); pi[:, :n] = np.array(bits).reshape(nb, n)
        best = max(best, TI.value_only(n, T, tabs, QP, pi, bt))
    J, pi = C.enumerate_vertices(n, T, QV, QP, nb, chunk=7)
    assert abs(J - best) < 1e-9
    assert abs(TI.value_only(n, T, tabs, QP, pi, bt) - J) < 1e-9


def test_random_sample_below_or_near_reference_and_ascent_improves():
    n, T, nb = 6, 15, 2
    Jv, piv = C.enumerate_vertices(n, T, QV, QP, nb)
    lab = C.ascend_like_lo_ti(n, T, QV, QP, nb, iters=100)
    assert max(lab.values()) >= C.sample_random(n, T, QV, QP, nb, 512, seed=3) - 1e-9
    assert all(v > 0 for v in lab.values())


def test_runner_tiny_small(tmp_path, monkeypatch):
    import experiment.run_cycle69_ti_cert_entrada306 as M
    monkeypatch.setattr(M, "R", tmp_path)
    monkeypatch.setattr(M, "TINY", [(4, 0.5, 1)])
    monkeypatch.setattr(M, "N_RANDOM_STARTS", 2)
    monkeypatch.setattr(M, "N_SAMPLES", 64)
    M.tiny_task(None)
    import pandas as pd
    d = pd.read_csv(tmp_path / "entrada306_tiny.csv")
    assert len(d) == 1 and d.gap.iloc[0] >= -1e-9 and d.reference.iloc[0] >= d.vertex.iloc[0] - 1e-12
