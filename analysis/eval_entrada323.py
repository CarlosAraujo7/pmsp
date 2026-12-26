"""analysis/eval_entrada323.py: camada de memoria e capturas com o B* corrigido; previsoes P323-1..5 (pre-especificada)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

R = Path(__file__).resolve().parents[1] / "results"
D = pd.read_csv(R / "entrada323_bstar.csv").drop_duplicates(["kind", "cell", "h"])
fine = D.sort_values("h").groupby(["kind", "cell"]).first()                    # a malha mais fina de cada celula
coarse = D.sort_values("h").groupby(["kind", "cell"]).last()
err = (coarse.value - fine.value).rename("mesh_diff")                          # diferenca entre as duas malhas = escala do erro
K = pd.read_csv(R / "entrada321_kg_precise.csv").set_index("cell")
rows = []
for c in ("X10", "X25", "X40", "XN200", "X400"):
    e = json.loads((R / f"entrada318_{c}.json").read_text())
    S, b = max(e["Vti50"], e["Vti100"], e["Vti200"]), fine.value[("main", c)]
    rows.append(dict(cell=c, n=e["n"], S=S, B_old=e["bstar"], B=b, mesh_diff=err[("main", c)], sim=coarse.sim[("main", c)], sim_hw=coarse.sim_hw[("main", c)], O=e["oracle"], layer_old=e["bstar"] - S, layer=b - S,
                     layer_levels=(b - S) * e["n"] / 100, kg=K.kg[c], kg_hw=K.hw[c], capture_old=K.capture[c], capture=(K.kg[c] - S) / (b - S), capture_hw=K.hw[c] / (b - S)))
M = pd.DataFrame(rows).set_index("cell")
A = pd.read_csv(R / "entrada311_table.csv").set_index(["lam", "n"])
L = pd.read_csv(R / "entrada312_table.csv")
rows = []
for lam in (2.0, 8.0):
    for n in (100, 200, 400):
        k = ("drift", f"n{n}_lam{lam:g}")
        a, b = A.loc[(lam, n)], fine.value[k]
        g = L[(L.learner == "kg_drift") & (L.lam == lam) & (L.n == n)].iloc[0]
        rows.append(dict(lam=lam, n=n, S=a.S, B_old=a.B, B=b, mesh_diff=err[k], sim=coarse.sim[k], sim_hw=coarse.sim_hw[k], layer_old=a.B - a.S, layer=b - a.S, layer_levels=(b - a.S) * n / 100, kg=g["mean"], capture_old=g.capture, capture=(g["mean"] - a.S) / (b - a.S)))
F = pd.DataFrame(rows).set_index(["lam", "n"])
E = pd.read_csv(R / "entrada309_table.csv")
E["H_new"] = [M.layer[c[5:]] if c.startswith("mult_") else fine.value[("spread" if c.startswith("spread") else "truth", c)] - t for c, t in zip(E.cell, E.ti)]
E["Hhat_new"] = [fine.value[("em", f"{c}_N{N}")] - s for c, N, s in zip(E.cell, E.N, E.S_em)]
for x, n in ((M, "main"), (F, "drift"), (E[["cell", "N", "H", "H_new", "Hhat", "Hhat_new", "ti"]], "diagnostic")):
    x.to_csv(R / f"entrada323_{n}.csv", index=n != "diagnostic")
c = M.capture
lay = M.layer_levels
ev = [
    ("P323-1", f"layer at n=400: {M.layer['X400']:.3f} (old {M.layer_old['X400']:.3f})", bool(M.layer["X400"] < 0.75 * M.layer_old["X400"])),
    ("P323-2", f"KG capture at X25, XN200: {c['X25']:.2f}, {c['XN200']:.2f}", bool(min(c["X25"], c["XN200"]) >= 0.85)),
    ("P323-3", f"KG capture at n=400: {c['X400']:.2f} +- {M.capture_hw['X400']:.2f}", bool(c["X400"] >= 0.5)),
    ("P323-4", f"drift, lam=2: layer {F.layer[(2.0, 100)]:.2f} -> {F.layer[(2.0, 400)]:.2f}", bool(F.layer[(2.0, 400)] > F.layer[(2.0, 100)])),
    ("P323-5", f"static layer in levels at c=0.4: {lay['X40']:.2f}, {lay['XN200']:.2f}, {lay['X400']:.2f}", bool(lay["X40"] < lay["XN200"] < lay["X400"])),
]
V = pd.DataFrame(ev, columns=["id", "observed", "held"])
V.to_csv(R / "entrada323_predictions_eval.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(M.round(3).T.to_string()); print(F.round(3).T.to_string())
for N in (100, 500):
    e = E[E.N == N]
    print(N, "Spearman old/new", round(spearmanr(e.Hhat, e.H).correlation, 3), round(spearmanr(e.Hhat_new, e.H_new).correlation, 3), "side", int((np.sign(e.Hhat_new - .5) == np.sign(e.H_new - .5)).sum()), "bias", round((e.Hhat_new - e.H_new).mean(), 3), "cells >= 0.5:", int((e.H_new >= .5).sum()))
print("max |mesh diff|", err.abs().groupby("kind").max().round(4).to_dict()); print(V.to_string(index=False))
