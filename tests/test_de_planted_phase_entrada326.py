"""Entrada 326: o desenho constante reproduz a Entrada 322; no desenho por fase a copia boa muda nos dois cortes; o ETC reiniciado explora de novo em cada terco."""
import numpy as np

from pmsp import de_planted as DP
from pmsp import de_planted_phase as PP


def test_constant_design_reproduces_entry_322():
    for m in ("oracle", "rand", "ql_rt", "ap", "etc"):
        assert PP.run(3, 1, m, 99, "success", 0.5, "const") == DP.run_planted(3, 1, m, 99, "success", 0.5)


def test_good_copy_changes_at_both_cuts_and_is_uniform():
    K = np.array([PP.good_copies(s, 600, "phase")[0] for s in range(4000)])
    assert (K[:, 0] != K[:, 1]).all() and (K[:, 1] != K[:, 2]).all()
    assert all(abs((K[:, j] == a).mean() - 0.2) < 0.03 for j in range(3) for a in range(5))


def test_oracle_follows_the_phase_and_restart_beats_a_single_commit():
    assert PP.run(1, 1, "oracle", 5, "success", 0.9, "phase")[1] == 1.0
    h = {m: np.mean([PP.run(1, 1, m, s, "success", 0.9, "phase")[1] for s in range(3)]) for m in ("etc", "etc_restart")}
    assert h["etc_restart"] > h["etc"]
