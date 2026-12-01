"""Teste do relatorio do Ciclo 59 (analysis/report_entrada294_de_pc.py) sobre dados sinteticos: ganhos = aleatorio menos metodo, folga dinamica do ajuste, as 11 previsoes e os arquivos de saida."""
import json

import numpy as np
import pandas as pd

from analysis import report_entrada294_de_pc as REP

FIELDS = ["fun", "inst", "tag", "spec", "seed_i", "err", "lg", "lg250", "lg500", "lg750"]


def rows(fun, insts, tag, spec, mean_lg, rng):
    out = []
    for inst in insts:
        for s in range(3):
            lg = mean_lg + 0.05 * rng.standard_normal()
            out.append(dict(fun=fun, inst=inst, tag=tag, spec=spec, seed_i=s, err=10.0 ** lg, lg=lg, lg250=lg, lg500=lg, lg750=lg))
    return out


def synth(tmp_path):
    rng = np.random.default_rng(0)
    grid, lad, test = [], [], []
    base = {"randgrid": -1.0, "randc": -1.05, "default": -1.2, "val_single": -2.0, "mix_val": -2.1, "sched_val": -2.4, "jde": -1.5, "jade": -1.8, "shade": -2.1}
    spec_of = {"randgrid": ["randgrid"], "randc": ["randc"], "default": ["static", 5], "val_single": ["static", 3], "mix_val": ["mix", [0.5, 0.5] + [0.0] * 10],
               "sched_val": ["sched", [[0, 3], [500, 4]]], "jde": ["jde", 0.1], "jade": ["jade", 0.1], "shade": ["shade", 20]}
    for f in range(1, 25):
        for p in range(12):
            grid += rows(f, range(1, 6), "grid", json.dumps(["static", p], separators=(",", ":")), -1.0 - (0.1 * p if p != 3 else 1.0), rng)
        for k, sp in enumerate([["sched", [[0, 3], [250, 4]]], ["sched", [[0, 3], [500, 4]]], ["mix", [0.5, 0.5] + [0.0] * 10]]):
            lad += rows(f, range(1, 6), "ladder", json.dumps(sp, separators=(",", ":")), -2.3 if k == 1 else -1.9, rng)   # one schedule is clearly better than the best pair (-2.0)
        for tag, mu in base.items():
            test += rows(f, range(6, 16), tag, json.dumps(spec_of[tag], separators=(",", ":")), mu, rng)
    pd.DataFrame(grid, columns=FIELDS).to_csv(tmp_path / "de_pc_grid_tune_entrada294.csv", index=False)
    pd.DataFrame(lad, columns=FIELDS).to_csv(tmp_path / "de_pc_ladder_tune_entrada294.csv", index=False)
    pd.DataFrame(test, columns=FIELDS).to_csv(tmp_path / "de_pc_test_entrada294.csv", index=False)


def test_report_runs_on_synthetic_data_and_writes_the_outputs(tmp_path, monkeypatch, capsys):
    synth(tmp_path)
    monkeypatch.setattr(REP, "R", tmp_path)
    REP.main()
    G = pd.read_csv(tmp_path / "entrada294_gains.csv", index_col=0)
    assert list(G.index) == list(range(1, 25)) and set(REP.METHODS) <= set(G.columns)
    assert abs(G.val_single.mean() - 1.0) < 0.1 and abs(G.shade.mean() - 1.1) < 0.1 and abs(G.sched_val.mean() - 1.4) < 0.1
    P = pd.read_csv(tmp_path / "entrada294_predictions.csv")
    assert list(P.id) == [f"N{k}" for k in range(1, 12)] and set(P.ok) <= {0, 1}
    ok = dict(zip(P.id, P.ok))
    assert ok["N1"] == 1 and ok["N2"] == 1 and ok["N3"] == 1 and ok["N4"] == 1 and ok["N5"] == 1 and ok["N6"] == 0   # SHADE 1.1 vs single 1.0, schedule 1.4
    assert ok["N9"] == 1 and ok["N10"] == 1 and ok["N11"] == 1
    H = pd.read_csv(tmp_path / "entrada294_headroom.csv", index_col=0)
    assert len(H) == 24 and (H.headroom_tune > 0).all()                      # the schedule is better than the best single pair in the tuning data
    text = (tmp_path / "entrada294_report.txt").read_text(encoding="utf-8")
    assert "PREVISOES" in text and "previsoes confirmadas" in text
