"""Unit test for pmsp/de_bracket3.py (Entry 313): the diagonal lg[A,A,A] reproduces the fixed-strategy run of the frozen host
with the same seed (common random numbers), and lg[A,B,B] equals the two-segment run that switches at the first cut."""
import copy

import numpy as np

from pmsp import de_bracket3 as B3
from pmsp import de_host as DH


def _fixed(fun, inst, seed, plan, NP, D):
    f, fopt = DH.bbob(fun, inst)
    rng = np.random.default_rng(seed)
    pop = rng.uniform(DH.LOW, DH.HIGH, size=(NP, D))
    fit = np.asarray(f(pop), dtype=float)
    for a in plan:
        DH.generation(pop, fit, a, rng, f)
    return float(np.log10(max(float(fit.min()) - fopt, DH.FLOOR)))


def test_bracket3_consistency():
    NP, D, T, cuts = 20, 4, 30, (10, 20)
    row = B3.bracket3_run(3, 1, 123, NP=NP, D=D, T=T, cuts=cuts)
    for A in range(DH.NSTRAT):
        assert abs(row[f"lg{A}{A}{A}"] - _fixed(3, 1, 123, [A] * T, NP, D)) < 1e-12
    assert abs(row["lg122"] - _fixed(3, 1, 123, [1] * 10 + [2] * 20, NP, D)) < 1e-12
    assert abs(row["lg340"] - _fixed(3, 1, 123, [3] * 10 + [4] * 10 + [0] * 10, NP, D)) < 1e-12
