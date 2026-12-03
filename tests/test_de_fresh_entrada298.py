"""Testes da confirmacao em instancias novas (Entrada 298): executor (tarefas, sementes, retomada) e analise de ponta a ponta com dados sinteticos."""
import json
import shutil

import numpy as np
import pandas as pd

from analysis import report_entrada297_de_probe as AN
from analysis import report_entrada298_fresh as RP
from experiment import run_cycle61_de_probe_entrada297 as R297
from experiment import run_cycle62_de_fresh_entrada298 as RN
from pmsp import de_probe as PR

SEL = dict(mix=dict(K=200, shrink=0.1), fixed=dict(K=100, shrink=0.1))


def sphere(x):
    return np.sum(np.asarray(x) ** 2, axis=1)


def test_jobs_cover_fresh_instances_and_seeds_never_collide_with_entry_297():
    pj = RN.probe_jobs(SEL)
    assert len(pj) == 24 * 10 * 3 * 2 and {j[1] for j in pj} == set(range(16, 26)) and {j[4] for j in pj if j[3] == "mix"} == {200} and {j[4] for j in pj if j[3] == "fixed"} == {100}
    assert len(RN.control_jobs()) == 24 * 10 * 3 * 6
    s298 = {RN.seed_of(k, f, i, si) for k in ("probe", "controls") for f in range(1, 25) for i in range(16, 26) for si in range(3)}
    s297 = {R297.seed_of(st, f, i, si) for st in ("tune", "test") for f in range(1, 25) for i in range(1, 16) for si in range(3)}
    assert len(s298) == 2 * 24 * 10 * 3 and not (s298 & s297)


def test_probe_and_control_jobs_return_rows_and_resume_skips_the_done_ones(tmp_path):
    rows = RN.run_probe_job((3, 17, 1, "mix", 10), T=40, NP=20, D=5, problem=(sphere, 0.0))
    assert len(rows) == 1 and rows[0]["K"] == 10 and set(RN.PROBE_FIELDS) == set(rows[0])
    fake = lambda fun, inst, method, seed: dict(err=1.0, lg=-1.0)
    cr = RN.run_control_job((3, 17, 1, "arm2"), runner=fake)
    assert cr == [dict(fun=3, inst=17, seed_i=1, method="arm2", err=1.0, lg=-1.0)]
    p = tmp_path / "c.csv"
    p.write_text("fun,inst,seed_i,method,err,lg\n3,17,1,arm2,1.0,-1.0\n", encoding="utf-8")
    done = RN.load_done(p, "method")
    left = RN.pending(RN.control_jobs(), done)
    assert done == {(3, 17, 1, "arm2")} and len(left) == len(RN.control_jobs()) - 1


def synth24(insts, seed, noise=0.3):
    rng = np.random.default_rng(seed)
    means = {pr: np.random.default_rng(99).normal(0, 4.0, size=(24, len(fs))) for pr, fs in (("mix", PR.FEATS_MIX), ("fixed", PR.FEATS_FIX))}
    rows = []
    for probe, fs in (("mix", PR.FEATS_MIX), ("fixed", PR.FEATS_FIX)):
        for K in AN.KS:
            for c in range(1, 25):
                for inst in insts:
                    for si in range(3):
                        d = dict(fun=c, inst=inst, seed_i=si, probe=probe, K=K, **{k: np.nan for k in PR.FEATS_MIX + PR.FEATS_FIX})
                        d.update(dict(zip(fs, means[probe][c - 1] + noise * rng.standard_normal(len(fs)))))
                        for B in range(5):
                            d[f"lg{B}"] = (-5.0 if B == (c - 1) % 5 else -2.0) + noise * rng.standard_normal()
                        rows.append(d)
    return pd.DataFrame(rows)


def test_report_runs_end_to_end_on_synthetic_data_and_writes_ten_predictions(tmp_path, monkeypatch):
    shutil.copy(AN.R / "de_tune_entrada289.csv", tmp_path / "de_tune_entrada289.csv")
    synth24([1, 2, 3, 4, 5], 0).to_csv(tmp_path / "de_probe_tune_entrada297.csv", index=False)
    fr = synth24(list(range(16, 26)), 1)
    fr = fr[((fr.probe == "mix") & (fr.K == 200)) | ((fr.probe == "fixed") & (fr.K == 100))]
    fr.to_csv(tmp_path / "de_probe_fresh_entrada298.csv", index=False)
    rng = np.random.default_rng(3)
    rows = []
    for f in range(1, 25):
        for inst in range(16, 26):
            for si in range(3):
                for m in RN.METHODS:
                    lg = -3.0 if m == "rand" else (-5.0 if m == f"arm{(f - 1) % 5}" else -2.0)
                    rows.append(dict(fun=f, inst=inst, seed_i=si, method=m, err=10 ** lg, lg=lg + 0.2 * rng.standard_normal()))
    pd.DataFrame(rows).to_csv(tmp_path / "de_controls_fresh_entrada298.csv", index=False)
    (tmp_path / "entrada298_selected.json").write_text(json.dumps(SEL), encoding="utf-8")
    monkeypatch.setattr(RP, "R", tmp_path)
    monkeypatch.setattr(AN, "R", tmp_path)
    text, pr, gain, cells = RP.build(tmp_path)
    assert list(pr.id) == [f"D{i}" for i in range(1, 11)] and abs(pr.belief.sum() - 7.8) < 1e-9
    assert {"bayes_fixed", "bayes_mix", "pooled_single", "validated_strategy", "label_fixed"} <= set(gain.columns) and len(gain) == 24
    assert set(cells.host) == {"de_probe_mix", "de_probe_fixed"} and len(cells) == 48
    ok = pr.set_index("id").ok
    assert ok["D1"] and ok["D3"] and ok["D8"]                                              # classes are identifiable in the synthetic data
