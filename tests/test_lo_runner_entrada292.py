"""Teste de fumaca do executor do laboratorio LeadingOnes (Entrada 292) numa celula pequena fora da bateria registrada: gera os arquivos, os metodos e as colunas esperadas."""
import csv

import numpy as np

from analysis import lo_cells_entrada292 as C
from experiment import run_cycle57_lo_entrada292 as R


def test_smoke_cell(tmp_path):
    C.CELLS["SMOKE"] = dict(n=30, c=0.30, ks=[1, 2], lazy=None, q=(0.5, 1.0, 2.0), credit=0)
    try:
        R.run_cell("SMOKE", 20, 40, tmp_path)
    finally:
        del C.CELLS["SMOKE"]
    rows = list(csv.DictReader(open(tmp_path / "entrada292_lo_SMOKE_summary.csv", encoding="utf-8")))
    names = {r["method"] for r in rows}
    for m in ["rand", "fixed0", "fixed1", "mix_val", "sched_val", "oracle_inf", "oracle_class", "rg", "grg_def", "grg_tuned", "ql_std_def", "ql_rt_tuned", "ucb_def", "pg_tuned",
              "pm_def", "ap_tuned", "etc_def", "swucb_tuned"]:
        assert m in names
    for r in rows:
        assert 0.0 <= float(r["mean"]) <= 100.0
        assert int(r["n"]) == 40
    tune = list(csv.DictReader(open(tmp_path / "entrada292_lo_SMOKE_tune.csv", encoding="utf-8")))
    assert {r["family"] for r in tune} >= {"fixed", "mix", "sched", "grg", "ql_rt", "swucb"}
    z = np.load(tmp_path / "entrada292_lo_runs_SMOKE.npz")
    assert z["rand"].shape == (40,)
