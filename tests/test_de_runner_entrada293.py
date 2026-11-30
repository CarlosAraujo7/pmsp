"""Teste de fumaca do executor do Ciclo 58 (Entrada 293): todas as especificacoes de candidatos e de aprendizes constroem uma politica e rodam uma execucao curta de DE."""
import numpy as np

from experiment import run_cycle58_de_entrada293 as R
from pmsp import de_policies as DP


def test_ladder_candidates_and_learner_keys():
    sp = R.ladder_specs([3, 0, 4])
    assert len(sp) == 28
    assert sum(1 for s in sp if s[0] == "mix") == 10 and sum(1 for s in sp if s[0] == "sched") == 18
    L = R.learner_specs()
    assert len(L) == 14
    assert set(L) == set(R.LEARNER_KEYS)
    assert sum(len(v) for v in L.values()) == 5 * 3 * 2 + 5 * 2 + 8 * 2


def test_every_spec_runs_a_short_de():
    L = R.learner_specs()
    specs = [(s, "success") for s in R.ladder_specs([1, 2, 4])]
    for pts in L.values():
        specs += list(pts)
    seen = set()
    for spec, credit in specs:
        key = (R.spec_name(spec), credit)
        if key in seen:
            continue
        seen.add(key)
        sel = R.make_policy(spec, 777)
        out = DP.run_policy(8, 6, sel, 777, credit=credit, T=25)
        assert np.isfinite(out["lg"]) and abs(out["use"].sum() - 1.0) < 1e-9


def test_task_rows_have_all_fields():
    rows = R.do_task((8, 6, [(("grg", 3, 0.0), "rel_incumbent", "grg_rel")]))
    assert len(rows) == R.N_SEED
    assert set(rows[0]) == set(R.FIELDS)
    assert rows[0]["tag"] == "grg_rel"
