"""Teste da figura da Fase 3 (analysis/make_fig_cec_v10_probe.py): construida dos mesmos arquivos registrados da Entrada 297, com dados sinteticos. (Arquivo separado: os testes registrados nao foram tocados depois do hash.)"""
import shutil

import numpy as np
import pandas as pd

from analysis import make_fig_cec_v10_probe as FG
from analysis import report_entrada297_de_probe as AN
from pmsp import de_probe as PR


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


def test_probe_figure_is_built_from_the_registered_outputs(tmp_path, monkeypatch):
    for f in ("de_test_base_entrada289.csv", "entrada293_gains.csv"):
        shutil.copy(AN.R / f, tmp_path / f)
    synth24([1, 2, 3, 4, 5], 0).to_csv(tmp_path / "de_probe_tune_entrada297.csv", index=False)
    synth24(list(range(6, 16)), 1).to_csv(tmp_path / "de_probe_test_entrada297.csv", index=False)
    monkeypatch.setattr(AN, "R", tmp_path)
    AN.select_only()
    AN.main()
    d = FG.make(tmp_path, tmp_path / "f.pdf")
    assert (tmp_path / "f.pdf").stat().st_size > 1000 and d["eff"]["bayes"] > 0.9 and d["eff"]["direct"] < d["eff"]["bayes"]


def test_probe_table_and_the_hidden_label_row_of_the_potential_table(tmp_path, monkeypatch):
    import json

    from analysis import make_tables_cec_v10 as TB
    for f in ("de_test_base_entrada289.csv", "entrada293_gains.csv"):
        shutil.copy(AN.R / f, tmp_path / f)
    synth24([1, 2, 3, 4, 5], 0).to_csv(tmp_path / "de_probe_tune_entrada297.csv", index=False)
    synth24(list(range(6, 16)), 1).to_csv(tmp_path / "de_probe_test_entrada297.csv", index=False)
    monkeypatch.setattr(AN, "R", tmp_path)
    AN.select_only()
    AN.main()
    G7 = pd.read_csv(tmp_path / "entrada297_gains.csv", index_col=0)
    # the instances 16-25 and the post hoc fixed-probe numbers: small synthetic frames with the registered columns
    PH = pd.DataFrame({k: G7.bayes for k in ("pooled_fixed", "bayes_fixed", "label_fixed")}, index=G7.index)
    PH["label_fixed"] = G7.label
    PH["pooled_fixed"] = G7.pooled
    G8 = pd.DataFrame(index=G7.index)
    for k in ("pooled_single", "validated_strategy", "pooled_mix", "bayes_mix", "label_mix", "direct_mix", "pooled_fixed", "bayes_fixed", "label_fixed"):
        G8[k] = G7.label if k.startswith("label") else (G7.pooled if k.startswith("pooled") else G7.bayes)
    tex = TB.probe_table(G7, PH, G8, 200, 100)
    assert "Bayes (class posterior)" in tex and "Label commit" in tex and tex.count("tabular") == 2 and "instances $16$--$25$" in tex and "ddagger" in tex
    ex = TB.probe_extra(pd.read_csv(tmp_path / "entrada297_cells.csv"))
    assert ex["with_potential"] + ex["without"] == ex["n_cells"] == 24 and ex["with_beyond"] <= ex["with_potential"]
    S = pd.read_csv(TB.R / "entrada296_summary.csv")
    tex2 = TB.potential_table(S, [("DE, hidden label, random-strategy probe", ex), ("DE, hidden label, pooled-strategy probe (fresh)", ex)])
    assert tex2.count("hidden label") == 2 and "dagger" in tex2 and tex2.count("&") > TB.potential_table(S).count("&")
    assert TB.potential_table(S, ex).count("hidden label") == 0 or "DE, hidden label (probe)" in TB.potential_table(S, ex)
