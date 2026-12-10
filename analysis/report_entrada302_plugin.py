"""
analysis/report_entrada302_plugin.py (Entrada 302, Ciclo 65)
===========================================================
Compara a politica offline (t, i) AFINADA POR DADOS (valor exato sob o modelo verdadeiro) com a (t, i) do modelo verdadeiro, o cronograma exato (X400: results/entrada300_x400_schedule_fix.json), o Thompson com as
tabelas verdadeiras e o Thompson com tabelas aprendidas das MESMAS execucoes de afinacao (results/entrada300_table.csv), e avalia as previsoes registradas em results/entrada302_predictions.csv.
Saidas: results/entrada302_table.csv, entrada302_predictions_eval.csv, entrada302_report.txt. Uso: python -m analysis.report_entrada302_plugin
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results"
CELLS = ["X10", "X25", "X40", "XN200", "X400"]


def main():
    T = pd.read_csv(R / "entrada300_table.csv").set_index("cell")
    T.loc["X400", "sched_exact"] = json.loads((R / "entrada300_x400_schedule_fix.json").read_text())["best_schedule"]
    rows = []
    for c in CELLS:
        p = json.loads((R / f"entrada302_plugin_{c}.json").read_text())
        r = T.loc[c]
        rows.append(dict(cell=c, sched=r.sched_exact, ti_model=r.ti, plugin=p["plugin_true"], plugin_hat=p["plugin_hat"], plugin_from=p["plugin_from"], thompson=r.thompson_ideal, ratio_ts=r.ratio_ts,
                         bstar=r.bstar, atoms=" ".join(f"{x:.2f}" for x in p["atoms"]), plugin_minus_ratio=p["plugin_true"] - r.ratio_ts, plugin_minus_model=p["plugin_true"] - r.ti,
                         plugin_minus_sched=p["plugin_true"] - r.sched_exact, plugin_minus_thompson=p["plugin_true"] - r.thompson_ideal))
    D = pd.DataFrame(rows)
    D.to_csv(R / "entrada302_table.csv", index=False)
    ev = [dict(id="P302-1", holds=int((D.plugin_minus_ratio >= 0).sum()) >= 4, detail=f"plugin >= ratio_ts in {int((D.plugin_minus_ratio >= 0).sum())} of 5"),
          dict(id="P302-2", holds=int((D.plugin_minus_model >= -0.5).sum()) >= 4, detail=f"plugin >= model (t,i) - 0.5 in {int((D.plugin_minus_model >= -0.5).sum())} of 5"),
          dict(id="P302-3", holds=int((D.plugin_minus_sched >= 0.5).sum()) >= 4, detail=f"plugin >= schedule + 0.5 in {int((D.plugin_minus_sched >= 0.5).sum())} of 5"),
          dict(id="P302-4", holds=int((D.plugin_minus_thompson >= -0.5).sum()) >= 4, detail=f"plugin >= thompson (true tables) - 0.5 in {int((D.plugin_minus_thompson >= -0.5).sum())} of 5")]
    E = pd.DataFrame(ev)
    E.to_csv(R / "entrada302_predictions_eval.csv", index=False)
    lines = ["Entrada 302 (politica offline (t, i) afinada por dados) -- relatorio registrado", "", D.round(3).to_string(index=False), "",
             f"Previsoes: {int(E.holds.sum())} de {len(E)} se confirmam", E.to_string(index=False)]
    (R / "entrada302_report.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    sys.exit(main())
