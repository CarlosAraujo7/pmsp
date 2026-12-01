"""Testes do controle do espaco de acoes (Entrada 294c): StaticDist = JADE com c = 0 e centros arbitrarios, o executor e o relatorio sobre dados sinteticos."""
import json

import numpy as np
import pandas as pd

from analysis import report_entrada294c_dist as REP
from experiment import run_cycle59b_dist_entrada294c as RUN
from pmsp import de_pc as PC
from pmsp import de_pc_dist as PD

FIELDS = ["fun", "inst", "tag", "spec", "seed_i", "err", "lg", "lg250", "lg500", "lg750"]


def test_static_dist_equals_jade_with_zero_rate_and_fixed_centres():
    rng1, rng2 = np.random.default_rng(3), np.random.default_rng(3)
    pop = np.zeros((500, 3))
    j = PC.JADE(c=0.0)
    j.muF, j.muCR = 0.7, 0.1
    F1, CR1 = j.params(0, pop, None, rng1)
    F2, CR2 = PD.StaticDist(0.7, 0.1).params(0, pop, None, rng2)
    assert np.array_equal(F1, F2) and np.array_equal(CR1, CR2)
    assert F2.min() > 0.0 and F2.max() <= 1.0 and CR2.min() >= 0.0 and CR2.max() <= 1.0
    s = PD.StaticDist(0.3, 0.9)
    before = (s.muF, s.muCR)
    s.update(0, F2, CR2, np.ones(500, bool), np.ones(500, bool), np.ones(500))
    assert (s.muF, s.muCR) == before                      # no adaptation


def test_runner_builds_the_controller_and_runs(monkeypatch):
    c = RUN.make_ctl(("dist", 5))
    assert isinstance(c, PD.StaticDist) and (c.muF, c.muCR) == PC.PAIRS[5]
    monkeypatch.setattr(RUN.B, "T", 30)
    rows = RUN.do_task((15, 6, [(("dist", 3), "dist")]))
    assert len(rows) == RUN.B.N_SEED and set(rows[0]) == set(FIELDS) and all(r["tag"] == "dist" for r in rows)
    a = RUN.do_task((15, 6, [(("dist", 3), "dist")]))
    assert [r["lg"] for r in a] == [r["lg"] for r in rows]


def test_validated_dist_picks_the_best_centre_with_the_checkpoint_tiebreak():
    tune = []
    for k in range(12):
        for inst in range(1, 6):
            for s in range(3):
                lg = -8.0                                    # every centre at the floor ...
                l750 = -8.0 if k == 7 else -6.0              # ... but centre 7 gets there sooner
                tune.append(dict(fun=1, inst=inst, tag="dist", spec=json.dumps(["dist", k], separators=(",", ":")), seed_i=s, err=0.0, lg=lg, lg250=-3.0, lg500=-7.0 if k == 7 else -5.0, lg750=l750))
    assert RUN.validated_dist(pd.DataFrame(tune), 1) == ("dist", 7)


def test_report_on_synthetic_data(tmp_path, monkeypatch):
    rng = np.random.default_rng(5)
    test, dist = [], []
    for f in range(1, 25):
        for inst in range(6, 16):
            for s in range(3):
                test.append(dict(fun=f, inst=inst, tag="randgrid", spec='["randgrid"]', seed_i=s, err=1.0, lg=0.0 + 0.01 * rng.standard_normal(), lg250=0.0, lg500=0.0, lg750=0.0))
                dist.append(dict(fun=f, inst=inst, tag="val_dist", spec='["dist",3]', seed_i=s, err=1.0, lg=-0.6 + 0.01 * rng.standard_normal(), lg250=0.0, lg500=0.0, lg750=0.0))
    pd.DataFrame(test, columns=FIELDS).to_csv(tmp_path / "de_pc_test_entrada294.csv", index=False)
    pd.DataFrame(dist, columns=FIELDS).to_csv(tmp_path / "de_pc_dist_test_entrada294c.csv", index=False)
    G = pd.DataFrame({m: np.full(24, 0.0) for m in ["randc", "default", "val_single", "mix_val", "sched_val", "jde", "jade", "shade"]}, index=range(1, 25))
    G["val_single"] = 0.3
    G["jade"] = 0.5
    G["shade"] = 0.5
    G.loc[[3, 4, 5, 6], "shade"] = 1.5                       # SHADE far ahead of the validated pair in four functions
    G.to_csv(tmp_path / "entrada294_gains.csv")
    monkeypatch.setattr(REP, "R", tmp_path)
    REP.main()
    P = pd.read_csv(tmp_path / "entrada294c_predictions.csv")
    assert list(P.id) == ["O1", "O2", "O3", "O4", "O5"] and set(P.ok) <= {0, 1}
    ok = dict(zip(P.id, P.ok))
    G2 = pd.read_csv(tmp_path / "entrada294c_gains.csv", index_col=0)
    assert abs(G2.val_dist.mean() - 0.6) < 0.05
    # val_dist 0.6 vs pair 0.3 (O1); SHADE minus val_dist = -0.1 in 20 functions and +0.9 in 4: mean +0.067 (O2) and ahead by >= 0.1 in 4 functions only (O3); JADE 0.5 below val_dist (O4)
    assert ok["O1"] == 1 and ok["O2"] == 1 and ok["O3"] == 0 and ok["O4"] == 1
    assert ok["O5"] == 1                                     # the four functions where SHADE beat the pair by >= 0.25: val_dist beats the pair there (0.6 vs 0.3)
    assert "PREVISOES" in (tmp_path / "entrada294c_report.txt").read_text(encoding="utf-8")
