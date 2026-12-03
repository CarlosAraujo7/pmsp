"""
analysis/make_fig_cec_v10_lab.py (Entries 292b, 292c, 295)
==========================================================
Figure of the hidden-quality laboratory for draft v10 of the CEC paper (cec/fig_cec_lab2.pdf; gitignored like the other fig_cec*.pdf).
(a) cell X40 (n = 100, T = 4000, hidden quality q in {0.3, 1, 3}): gain over the EXACT random-choice level, in points of n, of the offline ladder (validated single action,
    mixture, schedule), of the best generic learner and of the two structure-aware learners (Bayes-myopic, Thompson), against the exact informed oracle.
(b) paired difference to the validated schedule against the size n (information per run): structure-aware learners above zero and growing, the best generic learner below zero.
(c) robustness of the structure-aware learners to the prior (ideal, misspecified, a fine log-uniform grid without the true values) at n = 100 and n = 400.
Sources: results/entrada292b_series.csv, entrada292c_premium.csv, entrada295_table.csv, entrada295_lo_bayes_summary.csv, entrada295_lo_exact.csv.   Use: python -m analysis.make_fig_cec_v10_lab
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

S = pd.read_csv(R / "entrada292b_series.csv")
P = pd.read_csv(R / "entrada292c_premium.csv")
T5 = pd.read_csv(R / "entrada295_table.csv")
B5 = pd.read_csv(R / "entrada295_lo_bayes_summary.csv")
Z95 = 1.96
GREEN, ORANGE, BLUE = "#1b9e77", "#d95f02", "#1f77b4"


def srow(cell, m):
    return S[(S.cell == cell) & (S.method == m)].iloc[0]


def brow(cell, agent, prior="ideal"):
    return B5[(B5.cell == cell) & (B5.agent == agent) & (B5.prior == prior)].iloc[0]


def trow(cell, learner):
    return T5[(T5.cell == cell) & (T5.learner == learner)].iloc[0]


fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.16, 2.4), gridspec_kw={"width_ratios": [1.25, 1.0, 1.0], "wspace": 0.5})

# ---------------------------------------------------------------- (a) the ladder with the structure-aware rung at X40
rand_exact = float(trow("X40", "thompson_ideal").rand_exact)
inf_exact = float(trow("X40", "thompson_ideal").informed_exact)
items = [
    ("informed oracle (exact)", None, "oracle"),
    ("Bayes, myopic", ("b", "myopic"), GREEN),
    ("Thompson sampling", ("b", "thompson"), GREEN),
    ("validated schedule", ("s", "sched_val"), BLUE),
    ("best generic learner (AP)", ("s", "ap_tuned"), ORANGE),
    ("validated mixture", ("s", "mix_val"), BLUE),
    ("validated single action", ("s", "static_val"), BLUE),
]
ys = np.arange(len(items))[::-1]
for y, (lab, src, col) in zip(ys, items):
    if src is None:
        a.plot([inf_exact - rand_exact], [y], "D", color="black", ms=3.0)
        continue
    r = srow("X40", src[1]) if src[0] == "s" else brow("X40", src[1])
    a.errorbar([r["mean"] - rand_exact], [y], xerr=[Z95 * r["se"]], fmt="o", color=col, ms=3.0, elinewidth=0.7, capsize=1.5)
a.axvline(0, color="0.4", lw=0.5)
a.set_yticks(ys)
a.set_yticklabels([i[0] for i in items], fontsize=5.8)
a.set_xlabel("gain over random choice (points of $n$)")
a.set_title("(a) $n=100$, $T=0.4n^2$, hidden $q$", loc="left", fontsize=6.4)

# ---------------------------------------------------------------- (b) difference to the validated schedule against n
cells = ["X40", "XN200", "X400", "X800", "X1600"]
ns = [100, 200, 400, 800, 1600]
for agent, ls, nm in (("thompson", "-", "Thompson"), ("myopic", "--", "Bayes, myopic")):
    d = [trow(cc, f"{agent}_ideal").diff_vs_sched for cc in cells]
    h = [trow(cc, f"{agent}_ideal").hw90 for cc in cells]
    b.errorbar(ns, d, yerr=h, fmt=ls, color=GREEN, marker="o", ms=2.4, lw=0.9, elinewidth=0.6, capsize=1.2, label=nm)
gd, gh = [], []
for cc in cells:
    q = P[(P.cell == cc) & P.learner.isin(["ap_def", "ap_tuned", "pm_def"])].sort_values("premium").iloc[0]
    gd.append(-float(q.premium))
    gh.append(float(q.half_ci90))
b.errorbar(ns, gd, yerr=gh, fmt="-", color=ORANGE, marker="o", ms=2.4, lw=0.9, elinewidth=0.6, capsize=1.2, label="best generic (AP/PM)")
b.axhline(0, color=BLUE, lw=0.8)
b.text(1500, 0.18, "validated schedule", color=BLUE, fontsize=5, ha="right")
b.set_xscale("log", base=2)
b.set_xticks(ns)
b.set_xticklabels([str(n) for n in ns])
b.set_xlabel("size $n$ (information per run grows)")
b.set_ylabel("learner $-$ validated schedule (points)")
b.legend(fontsize=4.8, frameon=False, loc="center left", bbox_to_anchor=(0.0, 0.36), handlelength=1.5, labelspacing=0.2, borderaxespad=0.1)
b.set_title("(b) paired, 90% interval", loc="left", fontsize=6.4)

# ---------------------------------------------------------------- (c) robustness to the prior
pri = [("ideal", "black"), ("misspec", "#d7301f"), ("fine", "#2b8cbe")]
lab = {"ideal": "ideal prior", "misspec": "wrong prior", "fine": "fine grid"}
x0 = 0.0
xt, xl = [], []
for cc, nm in (("X40", "$n=100$"), ("X400", "$n=400$")):
    for k, agent in enumerate(("myopic", "thompson")):
        for j, (p, col) in enumerate(pri):
            r = trow(cc, f"{agent}_{p}")
            x = x0 + k * 4.8 + j * 1.0
            c.errorbar([x], [r.diff_vs_sched], yerr=[r.hw90], fmt="s" if agent == "myopic" else "o", color=col, ms=3.0, elinewidth=0.7, capsize=1.3,
                       label=lab[p] if (cc == "X40" and agent == "myopic") else None)
        xt.append(x0 + k * 4.8 + 1.0)
        xl.append(("Bayes" if agent == "myopic" else "Thompson") + "\n" + nm)
    x0 += 11.2
c.axhline(0, color=BLUE, lw=0.8)
c.set_xticks(xt)
c.set_xticklabels(xl, fontsize=4.6)
c.set_ylim(-0.95, 3.0)
c.set_ylabel("learner $-$ validated schedule (points)")
c.legend(fontsize=4.8, frameon=False, loc="upper left", handlelength=0.8, labelspacing=0.2, borderaxespad=0.1)
c.set_title("(c) wrong prior or support", loc="left", fontsize=6.4)
fig.savefig(ROOT / "cec" / "fig_cec_lab2.pdf", bbox_inches="tight")
(ROOT / "results" / "_scratch_probe").mkdir(exist_ok=True)
fig.savefig(ROOT / "results" / "_scratch_probe" / "fig_cec_lab2_preview.png", dpi=200, bbox_inches="tight")      # preview only (the directory is gitignored)
print("cec/fig_cec_lab2.pdf written")
