"""
analysis/make_fig_cec_lo.py (Entradas 292 e 292b)
=================================================
Figura do laboratorio LeadingOnes do rascunho v9 do artigo do CEC (cec/fig_cec_lo.pdf; gitignored como as outras fig_cec*.pdf).
(a) H40 (n = 100, T = 4000): ganho sobre o aleatorio, em pontos de n, dos competidores validados e dos aprendizes (IC95 da diferenca), com o oraculo exato.
(b) captura da folga exata sobre o aleatorio contra n (c = 0,40) para o cronograma validado, o GRG ajustado e o melhor entre PM e AP, sem e com qualidade oculta.
(c) deslocamento (n = 100, T = 4000): valor atingido pelo conhecimento offline TRANSFERIDO de H40 (acao, mistura, cronograma) e pelo melhor aprendiz transferido, contra o aleatorio e o otimo exato.
Fontes: results/entrada292_table.csv, entrada292b_series.csv, entrada292_lo_exact.csv, entrada292b_lo_exact.csv. Uso: python -m analysis.make_fig_cec_lo
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results"
plt.rcParams.update({"font.size": 6.5, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5, "font.family": "serif"})

T1 = pd.read_csv(R / "entrada292_table.csv")
S = pd.read_csv(R / "entrada292b_series.csv")
E = pd.concat([pd.read_csv(R / "entrada292_lo_exact.csv"), pd.read_csv(R / "entrada292b_lo_exact.csv")]).set_index("cell")
Z95 = 1.96


def row(df, cell, m):
    return df[(df.cell == cell) & (df.method == m)].iloc[0]


fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.16, 2.35), gridspec_kw={"width_ratios": [1.2, 1.05, 1.0], "wspace": 0.48})

# (a) escada em H40
items = [("exact oracle", None), ("validated schedule", "sched_val"), ("PM / AP (best)", "ap_tuned"), ("Q-Learning (random ties)", "ql_rt_def"), ("GRG (tuned)", "grg_tuned"),
         ("UCB1 (tuned)", "ucb_tuned"), ("explore-then-commit", "etc_tuned"), ("validated mixture", "mix_val"), ("validated single action", "static_val")]
rand = row(T1, "H40", "rand")
ys = np.arange(len(items))[::-1]
for y, (lab, m) in zip(ys, items):
    if m is None:
        a.plot([E.loc["H40", "dyn_class"] - E.loc["H40", "rand"]], [y], "D", color="black", ms=3.0)
        continue
    r = row(T1, "H40", m)
    d = r["mean"] - rand["mean"]
    ci = Z95 * np.hypot(r["se"], rand["se"])
    col = "#1f77b4" if m in ("sched_val", "mix_val", "static_val") else "#d95f02"
    a.errorbar([d], [y], xerr=[ci], fmt="o", color=col, ms=3.0, elinewidth=0.7, capsize=1.5)
a.axvspan(-0.5, 0.5, color="0.88", lw=0)
a.axvline(0, color="0.4", lw=0.5)
a.set_yticks(ys)
a.set_yticklabels([i[0] for i in items], fontsize=5.8)
a.set_xlabel("gain over random choice (points of $n$)")
a.set_title("(a) $n=100$, $T=0.4n^2$", loc="left", fontsize=7)

# (b) captura contra n
ns = [100, 200, 400, 800, 1600]
P16 = pd.read_csv(R / "entrada292c_premium.csv")
for cells, ls, tag in ((["H40", "N200", "H400", "H800"], "-", "homog."), (["X40", "XN200", "X400", "X800", "X1600"], "--", "hidden $q$")):
    for m, col, nm in (("sched_val", "#1f77b4", "validated schedule"), ("grg_tuned", "#2ca02c", "GRG (tuned)"), (None, "#d95f02", "PM/AP (best)")):
        ys_ = []
        for cc in cells:
            if cc == "X1600":
                q = P16[P16.cell == "X1600"]
                if m == "sched_val":
                    ys_.append(float(q.sched_capture.iloc[0]))
                elif m == "grg_tuned":
                    ys_.append(float(q[q.learner == "grg_tuned"].capture.iloc[0]))
                else:
                    ys_.append(float(q[q.learner.isin(["pm_def", "ap_def", "ap_tuned"])].capture.max()))
                continue
            if cc not in set(S.cell):
                ys_.append(np.nan)
                continue
            if m is None:
                ys_.append(max(row(S, cc, k)["cap_rand"] for k in ("pm_def", "pm_tuned", "ap_def", "ap_tuned")))
            else:
                ys_.append(row(S, cc, m)["cap_rand"])
        b.plot(ns[:len(ys_)], ys_, ls, color=col, marker="o", ms=2.4, lw=0.9, label=nm if ls == "-" else None)   # one legend entry per method; the line style is explained in the title
b.set_xscale("log", base=2)
b.set_xticks(ns)
b.set_xticklabels([str(n) for n in ns])
b.set_ylim(-0.16, 1.05)
b.set_xlabel("size $n$ (information per run grows)")
b.set_ylabel("capture of the exact headroom")
b.legend(fontsize=4.6, frameon=False, loc="lower center", ncol=3, handlelength=1.4, labelspacing=0.2, columnspacing=0.7, borderaxespad=0.1)
b.set_title("(b) solid: homogeneous, dashed: hidden $q$", loc="left", fontsize=5.6)

# (c) deslocamento
cells = ["SQ05", "SQ2"]
labs = ["random", "action", "mixture", "schedule", "learner", "optimum"]
w = 0.13
cols = ["0.55", "#1f77b4", "#6baed6", "#08519c", "#d95f02", "black"]
for i, cc in enumerate(cells):
    ex = E.loc[cc]
    best = max(((row(S, cc, k)["mean"], k) for k in [k for k in S[S.cell == cc].method if k.startswith("x_") and k.endswith("_tuned")]), key=lambda t: t[0])[0]
    vals = [row(S, cc, "rand")["mean"], row(S, cc, "x_static")["mean"], row(S, cc, "x_mix")["mean"], row(S, cc, "x_sched")["mean"], best, ex["dyn_class"]]
    for j, (v, col) in enumerate(zip(vals, cols)):
        c.bar(i + (j - 2.5) * w, v, w, color=col, lw=0, label=labs[j] if i == 0 else None)
c.set_xticks([0, 1])
c.set_xticklabels(["SQ05 ($q=0.5$)", "SQ2 ($q=2$)"])
c.set_ylim(55, 116)
c.set_ylabel("level reached (\\% of $n$)")
c.legend(fontsize=4.6, frameon=False, ncol=3, loc="upper center", handlelength=0.9, labelspacing=0.2, columnspacing=0.6, borderaxespad=0.1)
c.set_title("(c) knowledge from $q=1$, transferred", loc="left", fontsize=5.6)
fig.savefig(ROOT / "cec" / "fig_cec_lo.pdf", bbox_inches="tight")
print("cec/fig_cec_lo.pdf written")
