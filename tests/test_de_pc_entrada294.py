"""Testes de pmsp/de_pc.py (Entrada 294, Ciclo 59): o operador comum, o arquivo, os controladores (Static, RandGrid, Mix, Sched, jDE, JADE, SHADE) e a reprodutibilidade."""
import numpy as np

from pmsp import de_pc as PC


def sphere(X):
    return np.sum(np.asarray(X, float) ** 2, axis=1)


def fresh(NP=20, D=4, seed=0):
    rng = np.random.default_rng(seed)
    pop = rng.uniform(PC.LOW, PC.HIGH, size=(NP, D))
    return pop, sphere(pop), np.zeros((NP, D)), rng


def test_grid_and_default_pair():
    assert len(PC.PAIRS) == 12 and len(set(PC.PAIRS)) == 12
    assert PC.PAIRS[PC.DEFAULT_PAIR] == (0.5, 0.9)


def test_zero_f_zero_cr_keeps_the_parents():
    pop, fit, arch, rng = fresh()
    old, oldfit = pop.copy(), fit.copy()
    n = len(pop)
    narch, succ, rep, delta = PC.generation(pop, fit, arch, 0, np.zeros(n), np.zeros(n), rng, sphere)
    assert narch == 0 and not succ.any() and rep.all()        # v = x_i, so the trial equals the target (only the forced component comes from v)
    assert np.allclose(pop, old) and np.allclose(fit, oldfit) and np.allclose(delta, 0.0)


def test_archive_receives_exactly_the_replaced_parents():
    pop, fit, arch, rng = fresh(NP=30, D=5, seed=3)
    old = pop.copy()
    n = len(pop)
    narch, succ, rep, delta = PC.generation(pop, fit, arch, 0, np.full(n, 0.5), np.full(n, 0.9), rng, sphere)
    assert succ.any() and narch == int(succ.sum())
    assert np.allclose(arch[:narch], old[succ])
    assert (delta[succ] > 0).all() and (rep | ~succ).all()      # success implies replacement


def test_bounds_and_archive_size_over_many_generations():
    pop, fit, arch, rng = fresh(NP=25, D=6, seed=5)
    n, narch, best = len(pop), 0, fit.min()
    ctl = PC.RandGrid()
    for t in range(60):
        F, CR = ctl.params(t, pop, fit, rng)
        narch, succ, rep, delta = PC.generation(pop, fit, arch, narch, np.ones(n), CR, rng, sphere)   # F = 1 pushes trials outside
        assert pop.min() >= PC.LOW - 1e-12 and pop.max() <= PC.HIGH + 1e-12
        assert 0 <= narch <= n
        assert fit.min() <= best + 1e-12
        best = fit.min()
    assert arch[:narch].min() >= PC.LOW - 1e-12 and arch[:narch].max() <= PC.HIGH + 1e-12


def test_static_randgrid_mix_sched_params():
    pop = np.zeros((12000, 2))
    rng = np.random.default_rng(1)
    F, CR = PC.Static(0.7, 0.1).params(0, pop, None, rng)
    assert (F == 0.7).all() and (CR == 0.1).all()
    F, CR = PC.RandGrid().params(0, pop, None, rng)
    counts = np.array([np.sum((F == a) & (CR == b)) for a, b in PC.PAIRS])
    assert counts.sum() == 12000 and counts.min() > 800 and counts.max() < 1200
    q = np.zeros(12)
    q[2], q[7] = 0.25, 0.75
    F, CR = PC.Mix(q).params(0, pop, None, rng)
    share = np.mean((F == PC.PAIRS[7][0]) & (CR == PC.PAIRS[7][1]))
    assert 0.72 < share < 0.78 and np.all(np.isin(F, [PC.PAIRS[2][0], PC.PAIRS[7][0]]))
    s = PC.Sched([(0, 1), (5, 10)])
    assert tuple(np.ravel([s.params(4, pop[:1], None, rng)])) == (PC.PAIRS[1][0], PC.PAIRS[1][1])
    assert tuple(np.ravel([s.params(5, pop[:1], None, rng)])) == (PC.PAIRS[10][0], PC.PAIRS[10][1])
    Fc, CRc = PC.RandCont().params(0, pop, None, rng)
    assert Fc.min() >= 0.1 and Fc.max() <= 1.0 and CRc.min() >= 0.0 and CRc.max() <= 1.0


def test_jade_update_formulas_and_no_update_without_success():
    j = PC.JADE(c=0.1)
    F, CR = np.array([0.4, 0.8, 0.5]), np.array([0.2, 0.6, 0.9])
    j.update(0, F, CR, np.array([True, True, False]), np.array([True, True, False]), np.array([1.0, 1.0, 0.0]))
    assert abs(j.muCR - (0.9 * 0.5 + 0.1 * 0.4)) < 1e-12
    assert abs(j.muF - (0.9 * 0.5 + 0.1 * (0.4 ** 2 + 0.8 ** 2) / (0.4 + 0.8))) < 1e-12
    before = (j.muF, j.muCR)
    j.update(1, F, CR, np.zeros(3, bool), np.zeros(3, bool), np.zeros(3))
    assert (j.muF, j.muCR) == before


def test_jade_and_shade_params_ranges():
    rng = np.random.default_rng(2)
    pop = np.zeros((20000, 2))
    for ctl in (PC.JADE(0.1), PC.SHADE(5)):
        F, CR = ctl.params(0, pop, None, rng)
        assert F.min() > 0.0 and F.max() <= 1.0 and CR.min() >= 0.0 and CR.max() <= 1.0
        assert abs(CR.mean() - 0.5) < 0.02                      # N(0,5; 0,1) clipped at [0, 1]: barely clipped
        assert 0.45 < np.median(F) < 0.56                       # Cauchy(0,5; 0,1), truncated at 1 and redrawn below 0 (median about 0,51)


def test_shade_memory_update_weights_pointer_and_terminal_value():
    s = PC.SHADE(H=3)
    F, CR = np.array([0.4, 0.8, 0.5]), np.array([0.2, 0.6, 0.9])
    succ = np.array([True, True, False])
    s.update(0, F, CR, succ, succ, np.array([3.0, 1.0, 0.0]))                 # weights 0.75 and 0.25
    assert abs(s.MF[0] - (0.75 * 0.16 + 0.25 * 0.64) / (0.75 * 0.4 + 0.25 * 0.8)) < 1e-12
    assert abs(s.MCR[0] - (0.75 * 0.04 + 0.25 * 0.36) / (0.75 * 0.2 + 0.25 * 0.6)) < 1e-12
    assert s.k == 1
    s.update(1, F, np.array([0.0, 0.0, 0.9]), succ, succ, np.array([1.0, 1.0, 0.0]))   # max(S_CR) = 0: terminal value
    assert s.MCR[1] == s.TERMINAL and s.k == 2
    s.update(2, F, CR, succ, succ, np.array([1.0, 1.0, 0.0]))
    assert s.k == 0                                                          # circular pointer
    s.MCR[0] = s.TERMINAL
    s.update(3, F, CR, succ, succ, np.array([1.0, 1.0, 0.0]))                # a terminal slot stays terminal
    assert s.MCR[0] == s.TERMINAL and s.k == 1
    s.update(4, F, CR, np.zeros(3, bool), np.zeros(3, bool), np.zeros(3))    # no success: no change, no pointer move
    assert s.k == 1
    s.MCR[:] = s.TERMINAL
    F2, CR2 = s.params(0, np.zeros((50, 2)), None, np.random.default_rng(0))
    assert (CR2 == 0.0).all()


def test_jde_parameters_are_inherited_only_by_replaced_targets():
    j = PC.JDE(tau1=1.0, tau2=1.0, NP=6)
    rng = np.random.default_rng(4)
    pop = np.zeros((6, 2))
    F, CR = j.params(0, pop, None, rng)
    assert ((F >= 0.1) & (F <= 1.0)).all() and ((CR >= 0.0) & (CR <= 1.0)).all()
    rep = np.array([True, False, True, False, True, False])
    j.update(0, F, CR, rep.copy(), rep, np.zeros(6))
    assert np.allclose(j.Fi[rep], F[rep]) and np.allclose(j.Fi[~rep], 0.5)
    assert np.allclose(j.CRi[rep], CR[rep]) and np.allclose(j.CRi[~rep], 0.9)
    k = PC.JDE(tau1=0.0, tau2=0.0, NP=6)
    F0, CR0 = k.params(0, pop, None, rng)
    assert (F0 == 0.5).all() and (CR0 == 0.9).all()


def test_runs_are_reproducible_and_reach_the_floor_on_the_sphere():
    a = PC.run_pc(15, 6, PC.Static(0.5, 0.9), 77, T=200)
    b = PC.run_pc(15, 6, PC.Static(0.5, 0.9), 77, T=200)
    c = PC.run_pc(15, 6, PC.Static(0.5, 0.9), 78, T=200)
    assert np.isnan(a["lg250"])                                   # the checkpoints beyond T are not recorded
    assert a["err"] == b["err"] and a["lg"] == b["lg"] and a["err"] != c["err"]
    for ctl in (PC.Static(0.5, 0.9), PC.JADE(0.1), PC.SHADE(100), PC.JDE(0.1, 0.1)):
        r = PC.run_pc(1, 6, ctl, 5)
        assert r["lg"] == -8.0 and r["lg250"] <= -6.0
