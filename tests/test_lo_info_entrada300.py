"""Testes da Entrada 300 (laboratorio 2): gradiente da politica (t, i) em blocos, coerencia com o modulo exato, pareamento e comportamento dos aprendizes novos (pmsp/lo_ti.py, pmsp/lo_ctx.py)."""
import numpy as np

from pmsp import lo_bayes as LB
from pmsp import lo_ctx as LC
from pmsp import lo_exact as LX
from pmsp import lo_ti as TI

QV = np.array([0.3, 1.0, 3.0])
QP = np.array([1 / 3, 1 / 3, 1 / 3])


def test_block_gradient_matches_finite_differences_with_checkpoints():
    n, T, nb = 12, 45, 7
    tabs = TI.tables_q(n, QV)
    bt = TI.block_of(T, nb)
    pib = np.random.default_rng(1).random((nb, n + 1))
    J, G = TI.value_and_grad(n, T, tabs, QP, pib, bt, ckpt=10)          # checkpoints that do not divide T
    J2, G2 = TI.value_and_grad(n, T, tabs, QP, pib, bt, ckpt=1000)
    assert abs(J - J2) < 1e-10 and np.allclose(G, G2, atol=1e-10)
    for (b, i) in [(0, 0), (3, 4), (6, 11), (2, 7)]:
        e = 1e-6
        a = pib.copy(); a[b, i] += e
        c = pib.copy(); c[b, i] -= e
        fd = (TI.value_only(n, T, tabs, QP, a, bt) - TI.value_only(n, T, tabs, QP, c, bt)) / (2 * e)
        assert abs(fd - G[b, i]) < 1e-6 * max(1.0, abs(fd))


def test_schedule_start_reproduces_the_exact_schedule_value_and_ascent_does_not_decrease():
    n, T, nb = 12, 40, 8
    tabs = TI.tables_q(n, QV)
    p0 = TI.start_schedule(n, nb, T, 1.0, 0.0, 15)                       # switch at t = 15, inside block 3 (frac 0)
    ref = float(np.mean([LX.value(n, LX.forward(n, T, np.vstack([P0, P1]), LX.pol_switch_time(2, n, 1, 0, 15))) for (P0, P1) in tabs]))
    p1 = TI.start_schedule(n, nb, T, 1.0, 0.0, 15)
    J0 = TI.value_only(n, T, tabs, QP, p1, TI.block_of(T, nb))
    # block 3 covers t = 15..19, so the switch at 15 is on a block boundary: identical
    assert abs(J0 - ref) < 1e-9
    J, pib, hist = TI.ascend(n, T, tabs, QP, p0, nb, iters=15)
    assert all(b >= a - 1e-12 for a, b in zip(hist, hist[1:])) and J >= J0 - 1e-12 and pib.min() >= 0 and pib.max() <= 1


def test_fixed_arm_is_paired_with_the_frozen_bayes_simulator():
    n, T = 30, 300
    Pimp, _ = LX.tables(n, [1, 2])
    P1, P2 = np.ascontiguousarray(Pimp[0]), np.ascontiguousarray(Pimp[1])
    rg, lp = LC.ratio_grid()
    flat = np.ones((2, 10))
    z = np.zeros(n + 1)
    for arm in (0, 1):
        a, _ = LC.sim_ctx(n, T, P1, P2, QV, QP, 0, arm, 10, flat, flat, z, z, rg, lp, 200, 5_000_000)
        qg, lpr = LB.priors("ideal", QV, QP)
        b = LB.sim_bayes(n, T, P1, P2, QV, QP, qg, lpr, LB.AGENTS["fixed"], arm, 0, 200, 5_000_000)[0]
        assert np.allclose(a, b)


def test_learners_behave_sensibly_and_tuning_tables_converge():
    n, T = 30, 300
    Pimp, _ = LX.tables(n, [1, 2])
    P1, P2 = np.ascontiguousarray(Pimp[0]), np.ascontiguousarray(Pimp[1])
    rg, lp = LC.ratio_grid()
    z = np.zeros(n + 1)
    strong1 = np.zeros((2, 10)); strong1[1] = 1e6
    a0 = np.full((2, 10), 1.0); a0[1] = 1e6                              # prior P(improve) of arm 1 near 1, arm 0 near 1/2
    b0 = np.full((2, 10), 1.0); b0[1] = 1.0
    f, a1 = LC.sim_ctx(n, T, P1, P2, QV, QP, 1, 0, 10, a0, b0, z, z, rg, lp, 50, 7)
    assert (a1 > 0).all()
    att, suc = LC.sim_explore(n, T, P1, P2, QV, QP, 400, 300_000_000)
    tab = LC.smooth_tables(att, suc, min_att=200)
    assert np.max(np.abs(tab[0, :10] - P1[:10])) < 0.06                 # the q-free RLS_1 table is learned at low levels
    m = LC.bin_means(att, suc, n, 10)
    assert m.shape == (2, 10) and (m > 0).all() and (m < 1).all()
    # ratio_ts with the TRUE tables and a grid that contains q beats the worse fixed arm
    f3, _ = LC.sim_ctx(n, T, P1, P2, QV, QP, 3, 0, 10, a0, b0, P1, P2, QV.copy(), np.log(QP), 400, 11)
    fx = [LC.sim_ctx(n, T, P1, P2, QV, QP, 0, k, 10, a0, b0, z, z, rg, lp, 400, 11)[0].mean() for k in (0, 1)]
    assert f3.mean() > min(fx)
