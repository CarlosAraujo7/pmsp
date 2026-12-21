"""
analysis/report_entrada305_horizon.py (Entrada 305, Ciclo 68)
============================================================
Aprendizes conscientes do horizonte (KG, IDS) contra os degraus exatos da escada da informacao. Por celula:
  main    (Entrada 300): (t, i) e B* exatos (results/entrada300_exact_{cell}.json), a (t, i) por dados avaliada exatamente sob o verdadeiro
          (results/entrada302_plugin_{cell}.json, 'plugin_true') e o B* planejado no modelo ajustado (B*_fit3, repeticoes pareadas de
          results/entrada303_runs_{cell}.npz). Captura da camada do historico: (L - (t, i)) / (B* - (t, i)).
  spread  (Entrada 304): (t, i), B* exatos e B*_fit3, Thompson e Bayes-miope verdadeiros (results/entrada304_cell_*.json e _runs_*.npz);
          captura (L - (t, i)) / H com H = B* - (t, i), nas celulas com H >= 0,5 (a margem).
Meias larguras de 90% (1,645 erros-padrao); diferencas entre metodos simulados sao pareadas (mesmas repeticoes). Avalia
results/entrada305_predictions.csv. Saidas: results/entrada305_table_main.csv, entrada305_table_spread.csv, entrada305_predictions_eval.csv,
entrada305_report.txt. Uso: python -m analysis.report_entrada305_horizon
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results"
CELLS = ("X10", "X25", "X40", "XN200", "X400")
TS_ = (1000, 2500, 4000)
SPREADS = (1.5, 3.0, 10.0, 30.0)
Z = 1.645


def mhw(x):
    x = np.asarray(x, float)
    return float(x.mean()), Z * float(x.std(ddof=1)) / math.sqrt(len(x))


def main_table():
    rows = []
    for c in CELLS:
        ex = json.loads((R / f"entrada300_exact_{c}.json").read_text())
        pl = json.loads((R / f"entrada302_plugin_{c}.json").read_text())
        r5 = dict(np.load(R / f"entrada305_runs_main_{c}.npz"))
        r3 = dict(np.load(R / f"entrada303_runs_{c}.npz"))
        o5 = json.loads((R / f"entrada305_main_{c}.json").read_text())
        ti, bs = ex["ti"], ex["bstar"]
        row = dict(cell=c, ti=ti, bstar=bs, H=bs - ti, plugin=pl["plugin_true"], valid=all(o5["myopic_equal_entry303"].values()))
        for k, v in r5.items():
            row[k], row[f"{k}_hw"] = mhw(v)
        row["bstar_fit3"], row["bstar_fit3_hw"] = mhw(r3["bstar_fit3"])
        for m in ("true", "fit3", "fit5"):
            for ag in ("kg", "ids"):
                row[f"{ag}_{m}_capture"] = (row[f"{ag}_{m}"] - ti) / (bs - ti)
                row[f"{ag}_{m}_minus_my"], row[f"{ag}_{m}_minus_my_hw"] = mhw(r5[f"{ag}_{m}"] - r5[f"myopic_{m}"])
        row["kg_minus_ids_true"], row["kg_minus_ids_true_hw"] = mhw(r5["kg_true"] - r5["ids_true"])
        row["kg_fit3_minus_plugin"] = row["kg_fit3"] - row["plugin"]
        row["bstarfit3_minus_kgfit3"], row["bstarfit3_minus_kgfit3_hw"] = mhw(r3["bstar_fit3"] - r5["kg_fit3"])
        rows.append(row)
    return pd.DataFrame(rows)


def spread_table():
    rows = []
    for T in TS_:
        for s in SPREADS:
            t = f"{T}_{s:g}"
            o4 = json.loads((R / f"entrada304_cell_{t}.json").read_text())
            r4 = dict(np.load(R / f"entrada304_runs_{t}.npz"))
            r5 = dict(np.load(R / f"entrada305_runs_spread_{t}.npz"))
            o5 = json.loads((R / f"entrada305_spread_{t}.json").read_text())
            ti, bs = o4["ti"], o4["bstar"]
            H = bs - ti
            row = dict(T=T, s=s, ti=ti, bstar=bs, H=H, valid=o5["myopic_equal_entry304"])
            for k, v in r5.items():
                row[k], row[f"{k}_hw"] = mhw(v)
            for k in ("thompson", "bstar_fit3"):
                row[k], row[f"{k}_hw"] = mhw(r4[k])
            for k in ("kg_true", "ids_true", "kg_fit3", "thompson", "myopic_true", "bstar_fit3"):
                row[f"{k}_capture"] = (row[k] - ti) / H if H >= 0.5 else np.nan
            row["kg_minus_my_true"], row["kg_minus_my_true_hw"] = mhw(r5["kg_true"] - r5["myopic_true"])
            row["bstarfit3_minus_kgfit3"], row["bstarfit3_minus_kgfit3_hw"] = mhw(r4["bstar_fit3"] - r5["kg_fit3"])
            rows.append(row)
    return pd.DataFrame(rows)


def evaluate(M, S):
    out = []

    def add(pid, ok, detail):
        out.append(dict(id=pid, held=bool(ok), detail=detail))

    k = int(((M.kg_true_minus_my - M.kg_true_minus_my_hw) > 0).sum())
    add("P305-1", k >= 4, f"KG_true - myopic_true lower 90% bound > 0 in {k} of 5 main cells")
    k = int((M.kg_true_capture >= 0.25).sum())
    add("P305-2", k >= 3, f"KG_true capture >= 0.25 in {k} of 5 main cells; captures {np.round(M.kg_true_capture.values, 3).tolist()}")
    k = int((M.kg_fit3_minus_plugin > M.kg_fit3_hw).sum())
    add("P305-3", k >= 3, f"KG_fit3 - plugin (t,i) > 90% half-width in {k} of 5 main cells; diffs {np.round(M.kg_fit3_minus_plugin.values, 3).tolist()}")
    k = int(((M.bstarfit3_minus_kgfit3 - M.bstarfit3_minus_kgfit3_hw) > 0).sum())
    add("P305-4", k >= 4, f"B*_fit3 - KG_fit3 lower 90% bound > 0 in {k} of 5 main cells; diffs {np.round(M.bstarfit3_minus_kgfit3.values, 3).tolist()}")
    k = int((M.kg_minus_ids_true >= 0).sum())
    add("P305-5", k >= 4, f"KG_true - IDS_true >= 0 in {k} of 5 main cells; diffs {np.round(M.kg_minus_ids_true.values, 3).tolist()}")
    sel = S[S.H >= 0.5]
    k, m = int((sel.kg_true_capture >= 0.5).sum()), len(sel)
    add("P305-6", m > 0 and k >= math.ceil(2 * m / 3), f"spread cells with H >= 0.5: KG_true capture >= 0.5 in {k} of {m}")
    k = 0
    for T in TS_:
        a = S[(S["T"] == T) & (S.s == 30.0)].kg_minus_my_true.iloc[0]
        b = S[(S["T"] == T) & (S.s == 3.0)].kg_minus_my_true.iloc[0]
        k += int(a > b)
    add("P305-7", k == 3, f"KG_true - myopic_true larger at s=30 than at s=3 at {k} of 3 horizons")
    return pd.DataFrame(out)


def main():
    M, S = main_table(), spread_table()
    E = evaluate(M, S)
    M.to_csv(R / "entrada305_table_main.csv", index=False)
    S.to_csv(R / "entrada305_table_spread.csv", index=False)
    E.to_csv(R / "entrada305_predictions_eval.csv", index=False)
    lines = ["ENTRY 305 - horizon-aware learners (KG, IDS)", "", f"validation (myopic reproduces Entry 303 / 304): main {M.valid.tolist()}, spread {S.valid.tolist()}", "",
             "MAIN cells: ti, bstar, plugin, bstar_fit3 | kg/ids/myopic (true, fit3, fit5) | KG capture (true, fit3)"]
    for _, r in M.iterrows():
        lines.append(f"{r.cell:6s} ti {r.ti:.3f} B* {r.bstar:.3f} plugin {r.plugin:.3f} B*fit3 {r.bstar_fit3:.3f} | true kg {r.kg_true:.3f} ids {r.ids_true:.3f} my {r.myopic_true:.3f} | "
                     f"fit3 kg {r.kg_fit3:.3f} ids {r.ids_fit3:.3f} my {r.myopic_fit3:.3f} | fit5 kg {r.kg_fit5:.3f} ids {r.ids_fit5:.3f} my {r.myopic_fit5:.3f} (hw ~{r.kg_true_hw:.2f}) | "
                     f"cap kg true {r.kg_true_capture:.2f} fit3 {r.kg_fit3_capture:.2f}")
    lines += ["", "SPREAD cells: H | kg, ids, myopic (true) | thompson | kg_fit3 | bstar_fit3 | captures (kg true, kg fit3, bstar_fit3)"]
    for _, r in S.iterrows():
        lines.append(f"T {r['T']:4d} s {r.s:4g} ti {r.ti:.3f} H {r.H:.3f} | kg {r.kg_true:.3f} ids {r.ids_true:.3f} my {r.myopic_true:.3f} | ts {r.thompson:.3f} | kgfit3 {r.kg_fit3:.3f} | "
                     f"B*fit3 {r.bstar_fit3:.3f} | cap {r.kg_true_capture:.2f} {r.kg_fit3_capture:.2f} {r.bstar_fit3_capture:.2f}")
    lines += ["", "PREDICTIONS"] + [f"{r.id}: {'HELD' if r.held else 'FAILED'} - {r.detail}" for _, r in E.iterrows()]
    (R / "entrada305_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
