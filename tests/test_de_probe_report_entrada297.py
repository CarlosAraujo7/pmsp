"""Testes da analise da Entrada 297 (analysis/report_entrada297_de_probe.py) com dados sinteticos: o modelo de classe, os degraus da familia, a validacao cruzada e o LOFO."""
import numpy as np
import pandas as pd

from analysis import report_entrada297_de_probe as AN
from pmsp import de_probe as PR

CLASSES = [1, 2, 3, 4]


def synth(insts, seed, noise=0.3):
    """Quatro funcoes com medias de caracteristicas bem separadas; a melhor continuacao da funcao c e' c - 1 (as outras valem +3 no log-erro)."""
    rng = np.random.default_rng(seed)
    rows = []
    for probe, fs in (("mix", PR.FEATS_MIX), ("fixed", PR.FEATS_FIX)):
        for K in AN.KS:
            for c in CLASSES:
                mu = 4.0 * np.eye(len(fs))[(c - 1) % len(fs)] * (1 + 0.1 * c)
                for inst in insts:
                    for si in range(3):
                        d = dict(fun=c, inst=inst, seed_i=si, probe=probe, K=K, **{k: np.nan for k in PR.FEATS_MIX + PR.FEATS_FIX})
                        d.update(dict(zip(fs, mu + noise * rng.standard_normal(len(fs)))))
                        for B in range(5):
                            d[f"lg{B}"] = (-5.0 if B == c - 1 else -2.0) + noise * rng.standard_normal()
                        rows.append(d)
    return pd.DataFrame(rows)


def test_fit_family_pool_label_and_class_table():
    tune = synth([1, 2, 3, 4, 5], 0)
    fit = AN.fit_family(tune, 100, 0.2, "mix")
    assert fit["classes"] == CLASSES and fit["G"].shape == (4, 5)
    assert fit["label"] == {1: 0, 2: 1, 3: 2, 4: 3}                                   # the best continuation of each class
    assert fit["pool"] in range(5) and abs(fit["G"].mean(0)[fit["pool"]] - fit["G"].mean(0).min()) < 1e-12


def test_bayes_learner_realises_the_label_potential_when_classes_are_identifiable():
    tune, test = synth([1, 2, 3, 4, 5], 0), synth([6, 7, 8], 1)
    fit = AN.fit_family(tune, 100, 0.2, "mix")
    runs = AN.eval_runs(test, fit, 100, "mix")
    fm = runs.groupby("fun").mean(numeric_only=True)
    assert fm.acc.mean() > 0.95
    pot, net = (fm.pooled - fm.label).mean(), (fm.pooled - fm.bayes).mean()
    assert pot > 1.0 and net / pot > 0.9                                              # efficiency close to one
    assert (fm.best <= fm.label + 1e-9).all() and (fm.rnd > fm.label).all()          # the hindsight best is a floor, random continuation is worse than the label


def test_cv_select_returns_a_configuration_of_the_grid_and_lofo_loses_the_label():
    tune = synth([1, 2, 3, 4, 5], 2)
    t, K, sh = AN.cv_select(tune, "mix")
    assert K in AN.KS and sh in AN.SHRINKS and len(t) == len(AN.KS) * len(AN.SHRINKS)
    AN.FUNS = CLASSES
    try:
        lo = AN.lofo(tune, synth([6, 7], 3), K, sh, "mix")
    finally:
        AN.FUNS = list(range(1, 25))
    fit = AN.fit_family(tune, K, sh, "mix")
    inf = AN.eval_runs(synth([6, 7], 3), fit, K, "mix").groupby("fun").mean(numeric_only=True)
    assert (lo.pooled - lo.bayes).mean() < (inf.pooled - inf.bayes).mean()           # a class never seen cannot be recognised


def test_bootstrap_interval_contains_the_mean():
    x = np.random.default_rng(0).standard_normal(24) + 0.5
    lo, hi = AN.boot_ci(x, b=2000)
    assert lo < x.mean() < hi


def synth24(insts, seed, noise=0.3):
    """24 funcoes com medias de caracteristicas distintas; a melhor continuacao da funcao c e' (c - 1) % 5."""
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


def test_main_runs_end_to_end_on_synthetic_data_and_writes_the_registered_outputs(tmp_path, monkeypatch):
    import shutil
    real = AN.R
    for f in ("de_test_base_entrada289.csv", "entrada293_gains.csv"):
        shutil.copy(real / f, tmp_path / f)
    synth24([1, 2, 3, 4, 5], 0).to_csv(tmp_path / "de_probe_tune_entrada297.csv", index=False)
    synth24(list(range(6, 16)), 1).to_csv(tmp_path / "de_probe_test_entrada297.csv", index=False)
    monkeypatch.setattr(AN, "R", tmp_path)
    AN.select_only()
    assert (tmp_path / "entrada297_selected.json").exists()
    AN.main()
    pr = pd.read_csv(tmp_path / "entrada297_predictions.csv")
    assert len(pr) == 14 and set(pr.id) == {f"C{i}" for i in range(1, 15)} and abs(pr.belief.sum() - 10.8) < 1e-9
    assert (tmp_path / "entrada297_report.txt").exists() and len(pd.read_csv(tmp_path / "entrada297_cells.csv")) == 24
    cells = pd.read_csv(tmp_path / "entrada297_cells.csv")
    assert {"host", "cell", "phi", "net", "net_alt", "m", "phi_n", "net_n", "free"} <= set(cells.columns)
    assert pr.set_index("id").loc["C1", "ok"] and pr.set_index("id").loc["C2", "ok"]       # classes are identifiable in the synthetic data
