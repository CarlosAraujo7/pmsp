"""Testes de pmsp/de_policies.py (Entrada 293): o laco run_policy reproduz run_de_credit e run_de bit a bit, e as politicas (Mix, Sched, GRG, SWUCB, UCBc) fazem o que dizem."""
import numpy as np

from pmsp import de_credit as DC
from pmsp import de_host as DH
from pmsp import de_policies as DP

FUN, INST, SEED, TT = 8, 6, 12345, 60


def test_run_policy_equals_run_de_credit_for_standard_selectors():
    for credit in ("success", "rel_incumbent", "log_incumbent"):
        sel = DH.make_selector("ql_rt", DH.NSTRAT, SEED + 7_919)
        a = DP.run_policy(FUN, INST, sel, SEED, credit=credit, T=TT)
        b = DC.run_de_credit(FUN, INST, "ql_rt", SEED, credit, T=TT)
        assert a["err"] == b["err"] and a["lg"] == b["lg"]


def test_sched_and_mix_degenerate_to_fixed_arm():
    ref = DH.run_de(FUN, INST, "arm2", SEED, T=TT)
    a = DP.run_policy(FUN, INST, DP.Sched([(0, 2)]), SEED, T=TT)
    b = DP.run_policy(FUN, INST, DP.Mix([0, 0, 1, 0, 0], 9), SEED, T=TT)
    assert a["err"] == ref["err"] == b["err"]
    assert abs(a["use"][2] - 1.0) < 1e-12


def test_sched_switches_at_the_right_generation():
    sel = DP.Sched([(0, 1), (30, 3)])
    assert [sel.select(0, t) for t in (0, 29)] == [1, 1]
    assert [sel.select(0, t) for t in (30, 59)] == [3, 3]
    r = DP.run_policy(FUN, INST, DP.Sched([(0, 1), (30, 3)]), SEED, T=TT)
    assert abs(r["use"][1] - 0.5) < 1e-12 and abs(r["use"][3] - 0.5) < 1e-12


def test_grg_patience_and_reset():
    g = DP.GRG(tau=3, K=5, seed=1)
    a0 = g.select(0, 0)
    for _ in range(2):
        g.update(a0, 0.0, 0, 0)
        assert g.select(0, 0) == a0                      # ainda dentro da paciencia
    g.update(a0, 1.0, 0, 0)                                # um sucesso zera o contador
    assert g.ct == 0
    for _ in range(3):
        g.update(a0, 0.0, 0, 0)
    assert g.ct == 3                                       # paciencia esgotada: o proximo select sorteia de novo
    g.select(0, 0)
    assert g.ct == 0
    r1 = DP.GRG(tau=1, K=5, seed=2)                        # tau = 1: continua enquanto der sucesso
    a = r1.select(0, 0)
    r1.update(a, 1.0, 0, 0)
    assert r1.select(0, 0) == a


def test_swucb_window_eviction_and_normalisation():
    s = DP.SWUCB(W=3, c=1.0, K=2, seed=0)
    for a, r in [(0, 0.5), (1, 1.0), (0, 0.25), (1, 0.0)]:
        s.select(0, 0)
        s.update(a, r, 0, 0)
    assert s.n.sum() == 3 and len(s.buf) == 3
    assert s.s.sum() <= 3.0 + 1e-12


def test_ucbc_with_sqrt2_equals_ucb1():
    a = DH.UCB1(5, 3)
    b = DP.UCBc(np.sqrt(2.0), 5, 3)
    rng = np.random.default_rng(5)
    for t in range(40):
        ka, kb = a.select(0, t), b.select(0, t)
        assert ka == kb
        r = float(rng.random())
        a.update(ka, r, 0, 0)
        b.update(kb, r, 0, 0)
