"""
analysis/report_entrada300_info.py (Entrada 300, Ciclo 63: laboratorio 2, a escada de informacao)
===============================================================================================
Le results/entrada300_exact_{cell}.json, entrada300_learn_{cell}.json e entrada300_runs_{cell}.npz (e os aprendizes da Entrada 295 e o cronograma validado simulado das Entradas 292/295, pareados repeticao a
repeticao) e avalia as 12 previsoes registradas em results/entrada300_predictions.csv. Saidas: results/entrada300_table.csv (escada por celula), entrada300_predictions_eval.csv, entrada300_report.txt.
Uso: python -m analysis.report_entrada300_info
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
PILOT_TI = {"X10": 39.756, "X25": 69.332, "X40": 88.659, "XN200": 89.748}
LEARNERS = ["myopic_ideal", "thompson_ideal", "ctx_ts", "ctx_eb", "ratio_ts"]
Z90 = 1.6448536269514722


def load(cell):
    ex = json.loads((R / f"entrada300_exact_{cell}.json").read_text())
    le = json.loads((R / f"entrada300_learn_{cell}.json").read_text())
    runs = dict(np.load(R / f"entrada300_runs_{cell}.npz"))
    b = dict(np.load(R / f"entrada295_lo_bayes_runs_{cell}.npz"))
    st = dict(np.load(R / (f"entrada295_lo_runs_{cell}.npz" if cell == "X10" else f"entrada292_lo_runs_{cell}.npz")))
    m = len(st["rand"])
    arr = {"sched_val": st["sched_val"][:m], "myopic_ideal": b["myopic_ideal"][:m], "thompson_ideal": b["thompson_ideal"][:m]}
    for k in ("ctx_ts", "ctx_eb", "ratio_ts"):
        arr[k] = runs[k][:m]
    return ex, le, arr


def paired(x, y):
    d = np.asarray(x, float) - np.asarray(y, float)
    return float(d.mean()), float(Z90 * d.std(ddof=1) / np.sqrt(len(d)))


def main():
    rows, ev = [], []
    D = {}
    for c in CELLS:
        ex, le, arr = load(c)
        D[c] = (ex, le, arr)
        row = dict(cell=c, n=ex["n"], T=ex["T"], sched_exact=ex["sched"], ti=ex["ti"], ti_from=ex["ti_from"], bstar=ex["bstar"], informed=ex["informed"], sched_val=float(arr["sched_val"].mean()),
                   eb_s=le["eb_s"], pairing_ok=le["pairing_fixed0_equal"])
        for L in LEARNERS:
            mu = float(arr[L].mean())
            row[L] = mu
            row[L + "_hw90"] = float(Z90 * arr[L].std(ddof=1) / np.sqrt(len(arr[L])))
            row[L + "_eff_vs_bstar"] = (mu - ex["sched"]) / (ex["bstar"] - ex["sched"])
            row[L + "_capture_inrun"] = (mu - ex["ti"]) / (ex["bstar"] - ex["ti"])
            row[L + "_minus_sched_paired"], row[L + "_minus_sched_hw90"] = paired(arr[L], arr["sched_val"])
        row["ti_eff_vs_bstar"] = (ex["ti"] - ex["sched"]) / (ex["bstar"] - ex["sched"])
        row["inrun_layer"] = ex["bstar"] - ex["ti"]
        row["info_cost"] = ex["informed"] - ex["bstar"]
        rows.append(row)
    T = pd.DataFrame(rows)
    T.to_csv(R / "entrada300_table.csv", index=False)

    def add(pid, ok, detail):
        ev.append(dict(id=pid, holds=bool(ok), detail=detail))
    for k, c in zip("abcd", ["X10", "X25", "X40", "XN200"]):
        ti = D[c][0]["ti"]
        add(f"P300-1{k}", ti >= PILOT_TI[c] - 0.10, f"ti={ti:.3f} pilot={PILOT_TI[c]:.3f}")
    ex4, _, a4 = D["X400"]
    th4 = float(a4["thompson_ideal"].mean())
    add("P300-2", abs(ex4["ti"] - th4) <= 0.5, f"ti={ex4['ti']:.3f} thompson={th4:.3f}")
    add("P300-3", ex4["bstar"] - ex4["ti"] >= 0.5, f"bstar-ti={ex4['bstar'] - ex4['ti']:.3f}")
    d4 = {c: paired(D[c][2]["ctx_ts"], D[c][2]["sched_val"])[0] for c in CELLS}
    add("P300-4", sum(v < 0 for v in d4.values()) >= 4, json.dumps({c: round(v, 3) for c, v in d4.items()}))
    d5 = {c: paired(D[c][2]["thompson_ideal"], D[c][2]["ctx_eb"])[0] for c in CELLS}
    add("P300-5", all(v > 0.5 for v in d5.values()), json.dumps({c: round(v, 3) for c, v in d5.items()}))
    d6 = {c: paired(D[c][2]["ratio_ts"], D[c][2]["thompson_ideal"])[0] for c in CELLS}
    add("P300-6", sum(abs(v) <= 0.5 for v in d6.values()) >= 4, json.dumps({c: round(v, 3) for c, v in d6.items()}))
    d7 = {c: max(float(D[c][2][L].mean()) - D[c][0]["ti"] for L in LEARNERS) for c in CELLS}
    add("P300-7", all(v <= 0.5 for v in d7.values()), json.dumps({c: round(v, 3) for c, v in d7.items()}))
    d8 = {c: (max(float(D[c][2][L].mean()) for L in LEARNERS) - D[c][0]["ti"]) / (D[c][0]["bstar"] - D[c][0]["ti"]) for c in CELLS}
    add("P300-8", all(v < 0.5 for v in d8.values()), json.dumps({c: round(v, 3) for c, v in d8.items()}))
    d9 = {c: paired(D[c][2]["ctx_eb"], D[c][2]["ctx_ts"])[0] for c in CELLS}
    add("P300-9", sum(v >= 0 for v in d9.values()) >= 4, json.dumps({c: round(v, 3) for c, v in d9.items()}))
    E = pd.DataFrame(ev)
    E.to_csv(R / "entrada300_predictions_eval.csv", index=False)
    lines = ["Entrada 300 (laboratorio 2: escada de informacao) -- relatorio registrado", ""]
    cols = ["cell", "sched_exact", "ti", "bstar", "informed", "sched_val"] + LEARNERS + ["inrun_layer", "info_cost", "eb_s", "pairing_ok"]
    lines.append(T[cols].round(3).to_string(index=False))
    lines += ["", "Eficiencia contra B* ((L - cronograma) / (B* - cronograma)) e captura da camada so' de aprendizado em execucao ((L - ti) / (B* - ti)):"]
    eff = ["cell", "ti_eff_vs_bstar"] + [L + "_eff_vs_bstar" for L in LEARNERS] + [L + "_capture_inrun" for L in LEARNERS]
    lines.append(T[eff].round(3).to_string(index=False))
    lines += ["", f"Previsoes: {int(E.holds.sum())} de {len(E)} se confirmam", E.to_string(index=False)]
    (R / "entrada300_report.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    sys.exit(main())
