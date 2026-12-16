"""
analysis/report_entrada304_spread.py (Entrada 304, Ciclo 67)
===========================================================
A varredura de informatividade: por celula (T, s), a camada do historico H = B* - (t, i), o valor da informacao perfeita alem do estado EVPI = oraculo - (t, i), a parcela H / (oraculo - cronograma) e a captura de
H pelos aprendizes (Thompson e Bayes-miope com o modelo verdadeiro) e pela politica planejada sobre o modelo ajustado (B*_fit3): (L - (t, i)) / H, nas celulas com H >= 0,5 (a margem). Avalia
results/entrada304_predictions.csv. Diferencas contra degraus exatos usam a meia largura de 90% do metodo simulado; B*_fit3 - Thompson e' pareada.
Saidas: results/entrada304_table.csv, entrada304_predictions_eval.csv, entrada304_report.txt. Uso: python -m analysis.report_entrada304_spread
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results"
TS_ = (1000, 2500, 4000)
SPREADS = (1.5, 3.0, 10.0, 30.0)


def main():
    rows = []
    for T in TS_:
        for s in SPREADS:
            t = f"{T}_{s:g}"
            o = json.loads((R / f"entrada304_cell_{t}.json").read_text())
            runs = dict(np.load(R / f"entrada304_runs_{t}.npz"))
            H = o["bstar"] - o["ti"]
            row = dict(T=T, s=s, c=o["c"], schedule=o["schedule"], level_class=o["level_class"], ti=o["ti"], bstar=o["bstar"], oracle=o["oracle"], H=H, evpi=o["oracle"] - o["ti"],
                       share=H / (o["oracle"] - o["schedule"]) if o["oracle"] > o["schedule"] else np.nan)
            for k in ("thompson", "myopic", "bstar_fit3"):
                row[k] = float(runs[k].mean())
                row[f"{k}_hw"] = 1.645 * runs[k].std(ddof=1) / math.sqrt(len(runs[k]))
                row[f"{k}_minus_ti"] = row[k] - o["ti"]
                row[f"{k}_capture"] = (row[k] - o["ti"]) / H if H >= 0.5 else np.nan
            d = runs["bstar_fit3"] - runs["thompson"]
            row["fit_minus_thompson"] = float(d.mean())
            row["fit_minus_thompson_hw"] = 1.645 * d.std(ddof=1) / math.sqrt(len(d))
            rows.append(row)
    D = pd.DataFrame(rows)
    D.to_csv(R / "entrada304_table.csv", index=False)
    mono = sum(bool(np.all(np.diff(D[D["T"] == T].sort_values("s").H.values) > 0)) for T in TS_)
    low = int((D[D.s == 1.5].H < 0.5).sum())
    high = int((D[D.s == 30.0].H >= 1.0).sum())
    myo = sum(bool(D[(D["T"] == T) & (D.s == 30.0)].myopic_minus_ti.iloc[0] < D[(D["T"] == T) & (D.s == 3.0)].myopic_minus_ti.iloc[0]) for T in TS_)
    big = D[D.H >= 0.5]
    m = len(big)
    need = math.ceil(2 * m / 3)
    cap = int((big.bstar_fit3_capture >= 0.5).sum())
    beat = int((big.fit_minus_thompson >= 0).sum())
    ev = [dict(id="P304-1", holds=mono >= 2, detail=f"H strictly increasing in s at {mono} of 3 budgets"),
          dict(id="P304-2", holds=low == 3, detail=f"H < 0.5 at s = 1.5 in {low} of 3"),
          dict(id="P304-3", holds=high >= 2, detail=f"H >= 1.0 at s = 30 in {high} of 3"),
          dict(id="P304-4", holds=myo == 3, detail=f"myopic - (t,i) lower at s = 30 than at s = 3 in {myo} of 3"),
          dict(id="P304-5", holds=m > 0 and cap >= need, detail=f"B*_fit3 captures >= 0.5 of H in {cap} of {m} cells with H >= 0.5 (need {need})"),
          dict(id="P304-6", holds=m > 0 and beat >= need, detail=f"B*_fit3 >= Thompson (true model) in {beat} of {m} cells with H >= 0.5 (need {need})")]
    E = pd.DataFrame(ev)
    E.to_csv(R / "entrada304_predictions_eval.csv", index=False)
    cols = ["T", "s", "schedule", "ti", "bstar", "oracle", "H", "evpi", "share", "thompson", "myopic", "bstar_fit3"]
    cols2 = ["T", "s", "thompson_capture", "myopic_capture", "bstar_fit3_capture", "fit_minus_thompson", "fit_minus_thompson_hw", "bstar_fit3_hw"]
    lines = ["Entrada 304 (varredura de informatividade: q em {1/s, 1, s}) -- relatorio registrado", "", D[cols].round(3).to_string(index=False), "", D[cols2].round(3).to_string(index=False), "",
             f"proposicao (checagem): (t,i) <= B* + 0.2 em {int((D.ti <= D.bstar + 0.2).sum())} de 12; B* <= oraculo em {int((D.bstar <= D.oracle + 1e-9).sum())} de 12", "",
             f"Previsoes: {int(E.holds.sum())} de {len(E)} se confirmam", E.to_string(index=False)]
    (R / "entrada304_report.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    sys.exit(main())
