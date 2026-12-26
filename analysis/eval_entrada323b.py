"""analysis/eval_entrada323b.py (POST HOC): camadas e diagnostico com as celulas consertadas (Entrada 323b); confere S <= B* <= O e B* <= grade linear."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

R = Path(__file__).resolve().parents[1] / "results"
A = pd.read_csv(R / "entrada323_bstar.csv").sort_values("h").groupby(["kind", "cell"]).value.first()          # malha fina da bateria registrada
B = pd.read_csv(R / "entrada323b_bstar.csv").drop_duplicates(["kind", "cell", "method"])
P = B.pivot(index=["kind", "cell"], columns="method", values="value")
sim = B[B.method == "L16_h0.5"].set_index(["kind", "cell"])[["sim", "sim_hw"]]
E = pd.read_csv(R / "entrada309_table.csv")
M = pd.read_csv(R / "entrada323_main.csv").set_index("cell")
k = [("spread" if c.startswith("spread") else "truth", c) for c in E.cell]
main = E.cell.str.startswith("mult_").to_numpy()
E["B_true"] = [M.B[c[5:]] if m else P["L16_h0.25"][q] for c, m, q in zip(E.cell, main, k)]
E["sim"] = [M.sim[c[5:]] if m else sim.sim[q] for c, m, q in zip(E.cell, main, k)]
E["sim_hw"] = [M.sim_hw[c[5:]] if m else sim.sim_hw[q] for c, m, q in zip(E.cell, main, k)]
E["H_new"] = E.B_true - E.ti
e = [("em", f"{c}_N{N}") for c, N in zip(E.cell, E.N)]
E["B60"] = [P["G60"][q] for q in e]
E["B_ext"] = [2 * P["G60"][q] - P["G30"][q] for q in e]
E["Hhat_upper"], E["Hhat_new"] = E.B60 - E.S_em, E.B_ext - E.S_em
E["B_logodds"] = [A[q] for q in e]
E.to_csv(R / "entrada323b_diagnostic.csv", index=False)
if __name__ == "__main__":
    pd.set_option("display.width", 220)
    t = E[E.N == 500]
    print(t[["cell", "ti", "bstar", "B_true", "sim", "sim_hw", "H", "H_new", "Hhat", "Hhat_upper", "Hhat_new"]].round(3).to_string(index=False))
    print("truth: violates ti <= B*:", int((t.B_true < t.ti - 1e-6).sum()), " B* <= linear grid:", int((t.B_true > t.bstar + 1e-6).sum()), " value - sim:", round((t.B_true - t.sim).min(), 3), round((t.B_true - t.sim).max(), 3))
    print("EM: violates S <= B:", int((E.B_ext < E.S_em - 1e-6).sum()), " B <= O:", int((E.B_ext > E.O_em + 1e-6).sum()))
    ok = E.cell.str.startswith("mult_") | E.cell.str.endswith("s3") | E.cell.str.endswith("s1.5")
    d = (E.B_ext - E.B_logodds)[ok]
    print("EM, moderate fits: extrapolated minus log-odds solver, n =", len(d), "range", round(d.min(), 3), round(d.max(), 3))
    for N in (100, 500):
        s = E[E.N == N]
        for c in ("Hhat_upper", "Hhat_new"):
            print(N, c, "Spearman", round(spearmanr(s[c], s.H_new).correlation, 3), "| correct side", int(((s[c] >= .5) == (s.H_new >= .5)).sum()), "of", len(s), "| above margin", int((s.H_new >= .5).sum()), "| mean over-estimate", round((s[c] - s.H_new).mean(), 3), "| over-estimates in", int((s[c] > s.H_new).sum()))
        print(N, "published: Spearman", round(spearmanr(s.Hhat, s.H).correlation, 3), "side", int(((s.Hhat >= .5) == (s.H >= .5)).sum()))
        print("   near margin (|H-0.5|<0.05):", list(s.cell[(s.H_new - .5).abs() < .05]), " wrong side:", list(s.cell[(s.Hhat_new >= .5) != (s.H_new >= .5)]))
