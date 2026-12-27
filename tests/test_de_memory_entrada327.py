"""Entrada 327: a bifurcacao reproduz a execucao direta; a historia contem o estado; e o estimador acha memoria quando ela existe e nao a inventa quando nao existe."""
import numpy as np

from pmsp import de_host as DH
from pmsp import de_memory as M


def test_fork_matches_a_direct_run_and_history_contains_the_state():
    s1, h1, s2, h2, cost = M.fork_run(10, 101, 5, seg=50)
    f, fopt = DH.bbob(10, 101)
    rng = np.random.default_rng(5)
    pop = rng.uniform(DH.LOW, DH.HIGH, size=(M.NP, M.D))
    fit = np.asarray(f(pop), dtype=float)
    for a in [0] * 50 + [3] * 50 + [1] * 50:
        DH.generation(pop, fit, a, rng, f)
    assert np.isclose(cost[3, 1], np.log10(max(fit.min() - fopt, DH.FLOOR)))
    assert (h1[:5] == s1).all() and (h2[:, :5] == s2).all() and (h2[:, -len(h1):] == h1).all()


def _toy(memory, n=300):
    r = np.random.default_rng(0)
    h = r.integers(0, 2, n)
    S1, S2 = r.normal(size=(n, 3)), r.normal(size=(n, M.K, 3))
    z = (h + 0.3 * r.normal(size=n))[:, None]
    cost = r.normal(size=(n, 1, 1)) + 0.1 * r.normal(size=(n, M.K, M.K)) + 1.0
    if memory:
        cost[:, :, 0] += (h[:, None] - 0.5) - 0.5
        cost[:, :, 1] -= (h[:, None] - 0.5) + 0.5
    H1, H2 = np.hstack([S1, z]), np.concatenate([S2, np.repeat(z[:, None], M.K, 1)], 2)
    st = [("const", S1, S2), ("ridge", S1, S2)]
    a, b = M.value_cv(st, cost, 240, 1), M.value_cv(st + [("ridge", H1, H2)], cost, 240, 1)
    return (a - b).mean()


def test_estimator_finds_planted_memory_and_invents_none():
    assert _toy(True) > 0.4 and abs(_toy(False)) < 0.03
