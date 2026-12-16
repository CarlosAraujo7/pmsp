"""
analysis/report_entrada303_matched.py (Entrada 303, Ciclo 66)
============================================================
Separa, no laboratorio, a parte da perda do aprendiz online com tabelas aprendidas (`ratio_ts`) que vem da PRIOR/MODELO da parte que vem de aprender ONLINE: os aprendizes online com o modelo ajustado (Thompson e
Bayes-miope, 5 e 3 atomos) contra a politica offline (t, i) por dados (Entrada 302, valor exato) e contra a politica de Bayes otima sob o modelo ajustado (B*_fit, 3 atomos, simulada). Tambem a folga da otimizacao da
(t, i) do modelo verdadeiro (50 -> 100 e 200 blocos). Avalia results/entrada303_predictions.csv.
Diferencas entre metodos simulados sao PAREADAS (mesmas repeticoes); a meia largura de 90% e' 1,645 vezes o erro padrao da diferenca. Contra valores exatos (a (t, i), o B* exato) a meia largura e' a do metodo simulado.
Saidas: results/entrada303_table.csv, entrada303_refine.csv, entrada303_predictions_eval.csv, entrada303_report.txt. Uso: python -m analysis.report_entrada303_matched
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results"
CELLS = ["X10", "X25", "X40", "XN200", "X400"]
REFINE = {"X10": (100, 200), "X25": (100, 250), "X40": (100, 200), "XN200": (100, 200), "X400": (100, 200)}
SIM = ["ratio_ts", "ts_fit5", "my_fit5", "ts_fit3", "my_fit3", "ts_true", "my_true", "bstar_fit3", "bstar_true_sim"]


def hw(x):
    return 1.645 * np.std(x, ddof=1) / np.sqrt(len(x))


def main():
    P = pd.read_csv(R / "entrada302_table.csv").set_index("cell")
    rows, ref = [], []
    for c in CELLS:
        m = json.loads((R / f"entrada303_matched_{c}.json").read_text())
        runs = dict(np.load(R / f"entrada303_runs_{c}.npz"))
        p = P.loc[c]
        row = dict(cell=c, nrep=m["nrep"], ratio_equal_e300=m["ratio_ts_equal_entry300"], sched=p.sched, ti_model=p.ti_model, plugin=p.plugin, bstar_exact=m["bstar_exact"])
        for k in SIM:
            row[k] = float(runs[k].mean())
            row[f"{k}_hw"] = hw(runs[k])
        for k in ("ts_fit5", "my_fit5", "ts_fit3", "my_fit3", "bstar_fit3"):
            d = runs[k] - runs["ratio_ts"]
            row[f"{k}_minus_ratio"] = float(d.mean())
            row[f"{k}_minus_ratio_hw"] = hw(d)
            row[f"{k}_minus_plugin"] = row[k] - p.plugin
        gap = p.plugin - row["ratio_ts"]
        row["plugin_minus_ratio"] = gap
        row["share_prior_ts5"] = (row["ts_fit5"] - row["ratio_ts"]) / gap if gap >= 0.5 else np.nan
        row["bstar_fit3_minus_exact"] = row["bstar_fit3"] - m["bstar_exact"]
        row["bstar_sim_minus_exact"] = row["bstar_true_sim"] - m["bstar_exact"]
        rows.append(row)
        for B in REFINE[c]:
            r = json.loads((R / f"entrada303_refine_{c}_{B}.json").read_text())
            ref.append(dict(cell=c, nblocks=B, value_50=r["value_50"], value_start=r["value_start"], value=r["value"], gain=r["value"] - r["value_50"], iters=r["iters"]))
    D = pd.DataFrame(rows)
    F = pd.DataFrame(ref)
    D.to_csv(R / "entrada303_table.csv", index=False)
    F.to_csv(R / "entrada303_refine.csv", index=False)
    cnt = lambda s: int(s.sum())
    ev = [dict(id="P303-1", holds=cnt(D.ts_fit5_minus_ratio >= 0.5) >= 3, detail=f"ts_fit5 >= ratio_ts + 0.5 in {cnt(D.ts_fit5_minus_ratio >= 0.5)} of 5"),
          dict(id="P303-2", holds=cnt(D.ts_fit5_minus_plugin >= -0.5) >= 3, detail=f"ts_fit5 >= plugin (t,i) - 0.5 in {cnt(D.ts_fit5_minus_plugin >= -0.5)} of 5"),
          dict(id="P303-3", holds=cnt(D.bstar_fit3_minus_plugin >= 0.3) >= 3, detail=f"bstar_fit3 >= plugin (t,i) + 0.3 in {cnt(D.bstar_fit3_minus_plugin >= 0.3)} of 5"),
          dict(id="P303-4", holds=cnt(D.bstar_fit3_minus_exact >= -0.8) >= 4, detail=f"bstar_fit3 >= bstar exact - 0.8 in {cnt(D.bstar_fit3_minus_exact >= -0.8)} of 5"),
          dict(id="P303-5", holds=bool((F.gain < 0.15).all()), detail=f"max refinement gain {F.gain.max():.4f} (cell {F.loc[F.gain.idxmax(), 'cell']}, {int(F.loc[F.gain.idxmax(), 'nblocks'])} blocks)")]
    E = pd.DataFrame(ev)
    E.to_csv(R / "entrada303_predictions_eval.csv", index=False)
    val = [f"validation: ratio_ts reproduces Entry 300 run by run in {cnt(D.ratio_equal_e300)} of 5 cells",
           f"validation: |B* simulated on the grid - B* exact| <= 0.3 + {''}hw in {cnt((D.bstar_sim_minus_exact.abs() <= 0.3 + D.bstar_true_sim_hw))} of 5 cells"]
    cols = ["cell", "sched", "ti_model", "plugin", "ratio_ts", "ts_fit5", "my_fit5", "ts_fit3", "my_fit3", "ts_true", "my_true", "bstar_fit3", "bstar_true_sim", "bstar_exact"]
    cols2 = ["cell", "plugin_minus_ratio", "ts_fit5_minus_ratio", "ts_fit5_minus_ratio_hw", "my_fit5_minus_ratio", "ts_fit5_minus_plugin", "my_fit5_minus_plugin", "bstar_fit3_minus_plugin",
             "bstar_fit3_minus_exact", "share_prior_ts5", "bstar_sim_minus_exact"]
    lines = ["Entrada 303 (aprendizes online com o modelo ajustado; B* sob o modelo ajustado; refinamento da (t, i)) -- relatorio registrado", "", D[cols].round(3).to_string(index=False), "",
             D[cols2].round(3).to_string(index=False), "", F.round(4).to_string(index=False), "", *val, "", f"Previsoes: {int(E.holds.sum())} de {len(E)} se confirmam", E.to_string(index=False)]
    (R / "entrada303_report.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    sys.exit(main())
