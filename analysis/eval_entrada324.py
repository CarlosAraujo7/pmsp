"""analysis/eval_entrada324.py: capturas, perda em niveis contra o oraculo e previsoes P324-1..7 (pre-especificada)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from pmsp import lo_block as BK
from pmsp import lo_misspec as MS

R = Path(__file__).resolve().parents[1] / "results"
Q, W = np.array([0.3, 1.0, 3.0]), np.full(3, 1 / 3)
D = pd.read_csv(R / "entrada324_block.csv").set_index(["cell", "arm"])
M = pd.read_csv(R / "entrada323_main.csv").set_index("cell")
G = pd.read_csv(R / "entrada319_rate.csv")
rows = []
for cell in D.index.get_level_values(0).unique():
    n, T = int(D.loc[(cell, "kg"), "n"]), int(D.loc[(cell, "kg"), "T"])
    if cell in M.index:
        S, B, O = M.S[cell], M.B[cell], M.O[cell]
        Vt = json.loads((R / f"entrada318_{cell}.json").read_text())["Vt"]
    else:                                                                       # S = limite inferior da Entrada 319; sem B*
        S, B, Vt = float(G[(G.n == n) & (G.c == 0.4)].S.max()), np.nan, np.nan
        O = float(MS.oracle_value(n, T, *MS.truth_tables(n, "mult"), W))
    for arm in D.loc[cell].index:
        d = D.loc[(cell, arm)]
        rows.append(dict(cell=cell, n=n, arm=arm, mean=d["mean"], hw=d.hw, Vt=Vt, S=S, B=B, O=O, over_S=d["mean"] - S, capture=(d["mean"] - S) / (B - S), capture_hw=d.hw / (B - S),
                         loss_levels=(O - d["mean"]) * n / 100, loss_hw=d.hw * n / 100))
E = pd.DataFrame(rows).set_index(["cell", "arm"])
E.to_csv(R / "entrada324_table.csv")


def diff(cell, a, b):
    z = np.load(R / f"entrada324_runs_{cell}.npz")
    return BK.strat(z[a].astype(float) - z[b].astype(float), z["q"].astype(float).round(1), Q, W)


big = ("X800", "X1600")
L = E.loss_levels
cells = list(E.index.get_level_values(0).unique())
d4 = diff("X400", "bkg", "kg")
g = {a: L[("X1600", a)] / L[("X400", a)] for a in ("kg", "bkg", "btkg", "myopic")}
bt = {c: diff(c, "btkg", "bkg") for c in cells}
ev = [
    ("P324-1", f"n=400: BKG - KG = {d4[0]:.3f} +- {d4[1]:.3f}", d4[0] - d4[1] > 0),
    ("P324-2", f"n=400: BKG capture {E.capture[('X400', 'bkg')]:.2f} +- {E.capture_hw[('X400', 'bkg')]:.2f}", E.capture[("X400", "bkg")] >= 0.75),
    ("P324-3", f"KG loss in levels, n=1600 over n=800: {L[('X1600', 'kg')] / L[('X800', 'kg')]:.2f}", L[("X1600", "kg")] / L[("X800", "kg")] >= 1.5),
    ("P324-4", f"BKG loss in levels, n=1600 over n=400: {g['bkg']:.2f}", g["bkg"] <= 1.6),
    ("P324-5", "BKG - S_lower at n=800, 1600: " + ", ".join(f"{E.over_S[(c, 'bkg')]:.3f} +- {E.hw[(c, 'bkg')]:.3f}" for c in big), all(E.over_S[(c, "bkg")] - E.hw[(c, "bkg")] > 0 for c in big)),
    ("P324-6", "best GRG - V(t), n <= 400: " + ", ".join(f"{max(E['mean'][(c, a)] for a in ('grg_2n', 'grg_log')) - E.Vt[(c, 'kg')]:.2f}" for c in M.index), all(E["mean"][(c, a)] < E.Vt[(c, "kg")] for c in M.index for a in ("grg_2n", "grg_log"))),
    ("P324-7", "BTKG - BKG: " + ", ".join(f"{c} {v[0]:.3f}" for c, v in bt.items()), all(v[0] < 0.1 for v in bt.values())),
]
V = pd.DataFrame(ev, columns=["id", "observed", "held"])
V.to_csv(R / "entrada324_predictions_eval.csv", index=False)
pd.set_option("display.width", 220)
print(E.drop(columns=["Vt"]).round(3).to_string()); print("loss ratio 1600/400:", {k: round(v, 2) for k, v in g.items()}); print(V.to_string(index=False))
