"""Testes do executor do Ciclo 59 (experiment/run_cycle59_de_pc_entrada294.py): candidatos da escada, grades dos aprendizes, desempate, escolha dos pares validados e as especificacoes."""
import json

import numpy as np
import pandas as pd

from experiment import run_cycle59_de_pc_entrada294 as R
from pmsp import de_pc as PC


def test_ladder_has_28_candidates_and_valid_structure():
    specs = R.ladder_specs([0, 4, 7])
    assert len(specs) == 28
    mixes = [s for s in specs if s[0] == "mix"]
    scheds = [s for s in specs if s[0] == "sched"]
    assert len(mixes) == 10 and len(scheds) == 18
    for _, q in mixes:
        assert len(q) == 12 and abs(sum(q) - 1.0) < 1e-12 and set(np.flatnonzero(np.asarray(q) > 0)) <= {0, 4, 7}
    for _, ph in scheds:
        (s0, a), (s1, b) = ph
        assert s0 == 0 and s1 in (250, 500, 750) and a != b and {a, b} <= {0, 4, 7}
    assert len({R.spec_name(s) for s in specs}) == 28


def test_learner_grids_and_controllers():
    L = R.learner_specs()
    assert {k: len(v) for k, v in L.items()} == {"jde": 3, "jade": 3, "shade": 3}
    kinds = {"static": PC.Static, "randgrid": PC.RandGrid, "randc": PC.RandCont, "jde": PC.JDE, "jade": PC.JADE, "shade": PC.SHADE}
    for spec in [("static", 5), ("randgrid",), ("randc",), ("jde", 0.1), ("jade", 0.05), ("shade", 20)]:
        assert isinstance(R.make_ctl(spec), kinds[spec[0]])
    assert isinstance(R.make_ctl(("mix", [0.5, 0.5] + [0.0] * 10)), PC.Mix)
    assert isinstance(R.make_ctl(("sched", [[0, 1], [500, 2]])), PC.Sched)
    c = R.make_ctl(("static", 5))
    assert (c.F, c.CR) == (0.5, 0.9)
    assert R.make_ctl(("shade", 20)).H == 20 and R.make_ctl(("jde", 0.2)).t1 == 0.2


def test_seeds_are_distinct_and_deterministic():
    seeds = {R.seed_of(f, i, ("static", p), s) for f in (1, 2) for i in (1, 2) for p in range(12) for s in range(3)}
    assert len(seeds) == 2 * 2 * 12 * 3
    assert R.seed_of(3, 4, ("jade", 0.1), 1) == R.seed_of(3, 4, ("jade", 0.1), 1)


def test_rank_key_breaks_final_ties_by_the_checkpoints_and_best_of_by_order():
    def rows(fun, spec, lg, l750, l500=0.0, l250=0.0):
        return [dict(fun=fun, spec=spec, lg=lg, lg750=l750, lg500=l500, lg250=l250)] * 3
    df = pd.DataFrame(rows(1, "a", -8.0, -6.0) + rows(1, "b", -8.0, -8.0) + rows(1, "c", -7.0, -9.0) + rows(1, "d", -8.0, -8.0, l500=-1.0))
    nm, key = R.best_of(df, 1, ["a", "b", "c", "d"])
    assert nm == "d" and key[0] == -8.0                  # a, b and d tie on the final mean; b and d tie at 750; d has the better checkpoint 500
    assert R.best_of(df, 1, ["a", "b", "c"])[0] == "b"   # without d: b beats a at generation 750
    assert R.best_of(df, 1, ["a", "c"])[0] == "a"        # the final mean decides first (-8 against -7)
    df2 = pd.DataFrame(rows(1, "x", -8.0, -8.0) + rows(1, "y", -8.0, -8.0))
    assert R.best_of(df2, 1, ["x", "y"])[0] == "x" and R.best_of(df2, 1, ["y", "x"])[0] == "y"   # exact ties: the first listed


def make_tune_frames(best_pair=7):
    g = []
    for p in range(12):
        lg = -3.0 if p == best_pair else -1.0 - 0.01 * p
        for inst in range(1, 6):
            for s in range(3):
                g.append(dict(fun=1, inst=inst, tag="grid", spec=R.spec_name(("static", p)), seed_i=s, err=1.0, lg=lg, lg250=lg, lg500=lg, lg750=lg))
    return pd.DataFrame(g)


def test_validated_specs_pick_the_best_pair_and_fall_back_without_a_better_candidate():
    grid = make_tune_frames(best_pair=7)
    assert R.top_pairs(grid, 1, 3)[0] == 7
    top3 = R.top_pairs(grid, 1, 3)
    lad = []
    for sp in R.ladder_specs(top3):
        lg = -2.0                                         # every candidate worse than the best pair (-3)
        for inst in range(1, 6):
            for s in range(3):
                lad.append(dict(fun=1, inst=inst, tag="ladder", spec=R.spec_name(sp), seed_i=s, err=1.0, lg=lg, lg250=lg, lg500=lg, lg750=lg))
    lad = pd.DataFrame(lad)
    single, mix_v, sched_v = R.validated_specs(grid, lad, 1)
    assert single == ("static", 7) and mix_v == single and sched_v == single
    # now make one schedule better than the pair: it is accepted
    target = R.spec_name(R.ladder_specs(top3)[-1])
    lad.loc[lad.spec == target, ["lg", "lg250", "lg500", "lg750"]] = -4.0
    single, mix_v, sched_v = R.validated_specs(grid, lad, 1)
    assert mix_v == single and sched_v[0] == "sched" and R.spec_name(sched_v) == target


def test_do_task_rows_structure_and_reproducibility(monkeypatch):
    monkeypatch.setattr(R, "T", 30)
    items = [(("static", 5), "x"), (("jade", 0.1), "y")]
    a = R.do_task((15, 6, items))
    b = R.do_task((15, 6, items))
    assert len(a) == 2 * R.N_SEED and set(a[0]) == set(R.FIELDS)
    assert [r["lg"] for r in a] == [r["lg"] for r in b]
    assert {r["tag"] for r in a} == {"x", "y"} and all(json.loads(r["spec"]) for r in a)
