"""Teste do relatorio de potencial do Ciclo 59 (analysis/report_entrada294b_potential.py) sobre dados sinteticos: P_het (validacao cruzada), P_dyn, Phi e as previsoes N12-N15."""
import json

import numpy as np
import pandas as pd

from analysis import report_entrada294b_potential as REP

FIELDS = ["fun", "inst", "tag", "spec", "seed_i", "err", "lg", "lg250", "lg500", "lg750"]


def rows(fun, insts, tag, spec, mean_lg, rng, noise=0.02):
    out = []
    for inst in insts:
        for s in range(3):
            lg = mean_lg(inst) + noise * rng.standard_normal() if callable(mean_lg) else mean_lg + noise * rng.standard_normal()
            out.append(dict(fun=fun, inst=inst, tag=tag, spec=spec, seed_i=s, err=10.0 ** lg, lg=lg, lg250=lg, lg500=lg, lg750=lg))
    return out


def test_het_potential_detects_instance_specific_best_pairs_and_is_zero_without_them():
    rng = np.random.default_rng(1)
    grid = []
    for f in (1, 2):
        for p in range(12):
            if f == 1:      # homogeneous class: pair 3 is best everywhere
                mu = (lambda inst, p=p: -3.0 if p == 3 else -1.0)
            else:           # heterogeneous: the best pair depends on the instance (inst % 3), with a large gap
                mu = (lambda inst, p=p: -3.0 if p == (inst % 3) else -1.0)
            grid += rows(f, range(1, 6), "grid", json.dumps(["static", p], separators=(",", ":")), mu, rng)
    g = pd.DataFrame(grid, columns=FIELDS)
    P = REP.het_potential(g).loc[[1, 2]]                 # het_potential reindexes to the 24 functions: keep the two synthetic ones
    assert abs(P.loc[1]) < 0.05 and P.loc[2] > 1.0


def test_report_end_to_end_on_synthetic_data(tmp_path, monkeypatch):
    rng = np.random.default_rng(2)
    grid, lad = [], []
    for f in range(1, 25):
        for p in range(12):
            grid += rows(f, range(1, 6), "grid", json.dumps(["static", p], separators=(",", ":")), -3.0 if p == 5 else -1.0, rng)
        for k, sp in enumerate([["sched", [[0, 5], [250, 4]]], ["sched", [[0, 5], [500, 4]]], ["mix", [0.5, 0.5] + [0.0] * 10]]):
            mu = (-3.0 - (0.5 if (f > 20 and k == 1) else 0.0)) if sp[0] == "sched" else -2.5       # a clearly better schedule only for f > 20
            lad += rows(f, range(1, 6), "ladder", json.dumps(sp, separators=(",", ":")), mu, rng)
    pd.DataFrame(grid, columns=FIELDS).to_csv(tmp_path / "de_pc_grid_tune_entrada294.csv", index=False)
    pd.DataFrame(lad, columns=FIELDS).to_csv(tmp_path / "de_pc_ladder_tune_entrada294.csv", index=False)
    G = pd.DataFrame({m: rng.normal(0.0, 0.02, 24) for m in ["randc", "default", "val_single", "mix_val", "sched_val", "jde", "jade", "shade"]}, index=range(1, 25))
    G.loc[21:, "shade"] += 0.5                                                # SHADE gains where the schedule headroom is
    G.to_csv(tmp_path / "entrada294_gains.csv")
    monkeypatch.setattr(REP, "R", tmp_path)
    REP.main()
    pot = pd.read_csv(tmp_path / "entrada294b_potential.csv", index_col=0)
    assert len(pot) == 24 and (pot.loc[21:, "P_dyn"] > 0.3).all() and (pot.loc[:20, "P_dyn"].abs() < 0.1).all()
    P = pd.read_csv(tmp_path / "entrada294b_predictions.csv")
    assert list(P.id) == ["N12", "N13", "N14", "N15"] and set(P.ok) <= {0, 1}
    ok = dict(zip(P.id, P.ok))
    assert ok["N13"] == 1 and ok["N14"] == 1 and ok["N15"] == 1
    assert "PREVISOES" in (tmp_path / "entrada294b_report.txt").read_text(encoding="utf-8")
