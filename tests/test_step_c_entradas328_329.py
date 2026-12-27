"""Entradas 328 e 329: o rodizio reproduz uma execucao direta e a historia contem o estado; a regra de limiar com q conhecido e' o oraculo e desiste de vez."""
import numpy as np

from pmsp import de_host as DH
from pmsp import de_memory as M
from pmsp import de_memory_active as MA
from pmsp import lo_block as BK
from pmsp import lo_ladder as LL
from pmsp import lo_threshold as TH


def test_active_fork_matches_a_direct_run():
    s1, h1, s2, h2, cost = MA.fork_run(10, 101, 5, seg=50)
    f, fopt = DH.bbob(10, 101)
    rng = np.random.default_rng(5)
    pop = rng.uniform(DH.LOW, DH.HIGH, size=(M.NP, M.D))
    fit = np.asarray(f(pop), dtype=float)
    for a in [t % 5 for t in range(50)] + [2] * 50 + [4] * 50:
        DH.generation(pop, fit, a, rng, f)
    assert np.isclose(cost[2, 4], np.log10(max(fit.min() - fopt, DH.FLOOR)))
    assert (h1[:5] == s1).all() and (h2[:, :5] == s2).all() and (h2[:, -len(h1):] == h1).all()


def _arr(n):
    P1, P2 = LL.arrays(n, (1.0,))
    return P1[0].copy(), P2[0].copy()


def test_threshold_rule_with_a_point_prior_never_or_always_tries():
    P1, P2 = _arr(50)
    for q, lo, hi in ((0.3, 0, 0), (3.0, 1, 1000)):
        _, n2 = TH.sim(0, 50, 1000, P1, P2, np.array([q]), np.array([1.0]), 200, 1)
        assert n2.min() >= lo and n2.max() <= hi


def test_threshold_rule_tries_order_n_log_n_when_the_operator_is_bad():
    Q, W, r = np.array([0.3, 1.0, 3.0]), np.full(3, 1 / 3), []
    for n in (50, 100, 200):
        P1, P2 = _arr(n)
        T = int(0.4 * n * n)
        _, n2 = TH.sim(0, n, T, P1, P2, Q, W, 1500, 3)
        q = BK.sim_grg(n, 0, P1, P2, Q, W, 1, 1500, 3)[2]          # mesmo sorteio de q por semente
        r.append(n2[q == 0.3].mean() / (n * np.log(n)))
        assert n2[q == 3.0].mean() > 0.3 * T
    assert max(r) < 2 and max(r) / min(r) < 1.6
