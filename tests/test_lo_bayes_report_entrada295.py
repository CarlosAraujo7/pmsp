"""Teste do relatorio da Entrada 295 (analysis/report_entrada295_lo_bayes.py) sobre dados sinteticos: pareamento, eficiencia, captura, falta e as 13 previsoes."""
import json

import numpy as np
import pandas as pd

from analysis import report_entrada295_lo_bayes as REP

CELLS = ["X10", "X25", "X40", "X60", "XN200", "X400", "X800", "X1600"]
N = 600
RAND, INF = 80.0, 92.0
GAIN = {"X10": 0.3, "X25": 1.0, "X40": 1.5, "X60": 0.05, "XN200": 2.0, "X400": 2.5, "X800": 3.0, "X1600": 3.5}     # Thompson minus the validated schedule, by construction


def build(tmp):
    rng = np.random.default_rng(0)
    ex = {"entrada292_lo_exact.csv": ["X25", "X40"], "entrada292b_lo_exact.csv": ["XN200", "X400", "X800"], "entrada292c_lo_exact.csv": ["X1600"], "entrada295_lo_exact.csv": ["X10", "X60"]}
    for f, cells in ex.items():
        pd.DataFrame([dict(cell=c, n=100, T=4000, rand=RAND, dyn_informed=INF) for c in cells]).to_csv(tmp / f, index=False)
    pairing = {}
    for c in CELLS:
        sched = RAND + 0.7 * (INF - RAND) + rng.normal(0, 2.0, N)
        st = dict(rand=RAND + rng.normal(0, 2.0, N), fixed0=RAND + rng.normal(0, 2.0, N), sched_val=sched, ap_tuned=RAND + 0.45 * (INF - RAND) + rng.normal(0, 2.0, N))
        if c != "X1600":
            st.update(fixed1=st["rand"], mix_val=st["rand"], oracle_inf=INF + rng.normal(0, 1.0, N), oracle_class=st["rand"])
        name = f"entrada295_lo_runs_{c}.npz" if c in REP.NEW else f"entrada292_lo_runs_{c}.npz"
        np.savez(tmp / name, **{k: v.astype(np.float32) for k, v in st.items()})
        th = sched + GAIN[c] + rng.normal(0, 0.3, N)
        by = {"thompson_ideal": th, "myopic_ideal": th - (1.0 if c == "X800" else 0.2)}
        if c in ("X40", "X400"):
            by.update({"thompson_misspec": sched + 2.0 + rng.normal(0, 0.3, N), "myopic_misspec": sched + 1.0 + rng.normal(0, 0.3, N),
                       "thompson_fine": sched + 2.0 + rng.normal(0, 0.3, N), "myopic_fine": sched + 1.0 + rng.normal(0, 0.3, N)})
        np.savez(tmp / f"entrada295_lo_bayes_runs_{c}.npz", **{k: v.astype(np.float32) for k, v in by.items()})
        pairing[c] = {"fixed0_equal": True, "nrep_checked": 2000}
    (tmp / "entrada295_pairing_check.json").write_text(json.dumps(pairing), encoding="utf-8")


def test_report_on_synthetic_data(tmp_path, monkeypatch):
    build(tmp_path)
    monkeypatch.setattr(REP, "R", tmp_path)
    REP.main()
    P = pd.read_csv(tmp_path / "entrada295_predictions.csv")
    assert list(P.id) == [f"B{k}" for k in range(1, 14)] and set(P.ok) <= {0, 1}
    ok = dict(zip(P.id, P.ok))
    for k in ("B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B9", "B11", "B12", "B13"):
        assert ok[k] == 1, k
    assert ok["B10"] == 0                                        # in X10 Thompson is only 0.3 above the schedule: inside the margin
    T = pd.read_csv(tmp_path / "entrada295_table.csv")
    th = T[(T.cell == "X800") & (T.learner == "thompson_ideal")].iloc[0]
    assert abs(th.diff_vs_sched - 3.0) < 0.1 and 0.9 < th.capture < 1.0 and th.hw90 < 0.1
    assert abs(th.efficiency - 3.0 / (INF - th.sched_val)) < 0.05
    assert "PREVISOES" in (tmp_path / "entrada295_report.txt").read_text(encoding="utf-8")
