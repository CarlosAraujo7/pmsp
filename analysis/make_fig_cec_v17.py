"""
analysis/make_fig_cec_v17.py (Entradas 300, 305, 318, 319, 320, 321, 322): cec/fig_cec_v17.pdf
(a) escada de memoria do laboratorio, nivel final menos o melhor cronograma; (b) limite superior de O - V(t,i), em niveis, contra n (escala log), por tamanho de sondagem;
(c) os aprendizes do DE em D = 20: eficiencia no controle com efeito plantado contra o ganho na tarefa real sobre a estrategia agregada.
Uso: python -m analysis.make_fig_cec_v17
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis.make_tables_cec_v16 import ladder

plt.rcParams["pdf.fonttype"] = 42      # TrueType: o PDF eXpress da IEEE recusa Type 3

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results"
plt.rcParams.update({"font.size": 6.5, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5, "font.family": "serif", "mathtext.fontset": "dejavuserif"})
BLUE, ORANGE, AQUA, PINK, INK, GRID = "#257de0", "#f47230", "#00a383", "#c2185b", "#222222", "#d9d9d9"
fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.16, 2.05), gridspec_kw=dict(width_ratios=[1.25, 1.0, 1.0]))

E = ladder()
TH = pd.read_csv(R / "entrada329_threshold.csv").set_index(["arm", "cell"])["mean"]["thompson"]
K = pd.read_csv(R / "entrada324_table.csv").set_index(["arm", "cell"])
cells = list(E.index)
x = np.arange(len(cells))
a.axhline(0, color=INK, lw=0.6)
a.text(4.42, 0.1, "$V(t)$", fontsize=5.4, ha="right", va="bottom")
for col, name, ls, mk in (("O", "oracle $O$", ":", "D"), ("B", "whole history $B^*$", "--", "s"), ("Vti", "time and level $V(t,i)$", "-", "o"), ("Vi", "level only $V(i)$", "-.", "^")):
    a.plot(x, E[col] - E.Vt, ls=ls, color=INK, lw=0.8, marker=mk, ms=3, mfc=INK if mk == "o" else "white", label=name, zorder=3)
for col, name, colr, mk, dx in (("thompson_ideal", "Thompson", BLUE, "v", -0.16), ("myopic_ideal", "Bayes-myopic", ORANGE, "P", 0.16)):
    y = K["mean"]["myopic"][cells] if col == "myopic_ideal" else TH[cells]
    a.scatter(x + dx, y - E.Vt, color=colr, marker=mk, s=15, edgecolor="white", linewidth=0.4, label=name, zorder=4)
a.scatter(x, K["mean"]["kg"][cells] - E.Vt, color=PINK, marker="*", s=34, edgecolor="white", linewidth=0.4, label="KG", zorder=5)
a.scatter(x, K["mean"]["bkg"][cells] - E.Vt, color=AQUA, marker="x", s=14, linewidth=1.0, label="block KG", zorder=6)
a.set_xticks(x)
a.set_xticklabels(["100\n0.10", "100\n0.25", "100\n0.40", "200\n0.40", "400\n0.40"], fontsize=5.8)
a.set_xlabel("$n$ (top) and $c=T/n^2$ (bottom)", labelpad=1)
a.set_ylabel("points above $V(t)$")
a.set_ylim(-3.8, 10.4)
a.set_yticks([-2, 0, 2, 4, 6, 8, 10])
a.legend(fontsize=4.9, frameon=False, ncol=2, loc="upper left", handlelength=2.4, columnspacing=0.8, borderaxespad=0.1)
a.set_title("(a) laboratory: the memory ladder", fontsize=6.8, loc="left")

G = pd.read_csv(R / "entrada319_rate.csv")
g = G[np.isclose(G.c, 0.40)].groupby("n").gap_levels.min()
b.plot(g.index, g, color=INK, lw=1.0, marker="o", ms=2.5, label="bound for $V(t,i)$")
for arm, name, colr, mk in (("myopic", "Bayes-myopic", ORANGE, "P"), ("kg", "KG", PINK, "*"), ("bkg", "block KG", AQUA, "x")):
    k = K.loc[arm].loc[["X40", "XN200", "X400", "X800", "X1600"]]
    b.errorbar(k.n, k.loss_levels, yerr=k.loss_hw, color=colr, lw=1.0, marker=mk, ms=4, elinewidth=0.6, label=name)
H = pd.read_csv(R / "entrada329_threshold.csv").set_index(["arm", "cell"])
for arm, name, colr, mk in (("thompson", "Thompson", BLUE, "v"), ("tr", "threshold rule", INK, "d")):
    k = H.loc[arm].loc[["X40", "XN200", "X400", "X800", "X1600"]]
    b.errorbar(k.n, k.loss_levels, yerr=k.loss_hw, color=colr, lw=0.9, ls="--" if arm == "tr" else "-", marker=mk, ms=3, mfc="white" if arm == "tr" else colr, elinewidth=0.6, label=name)
b.set_xscale("log")
b.set_xticks([100, 200, 400, 800, 1600, 3200])
b.set_xticklabels(["100", "200", "400", "800", "1600", "3200"], fontsize=5.8)
b.minorticks_off()
b.set_ylim(0, 18)
b.set_xlabel("$n$ (log scale)", labelpad=1)
b.set_ylabel("levels")
b.legend(fontsize=5.2, frameon=False, loc="upper left", handlelength=2.0, borderaxespad=0.1)
b.set_title("(b) levels behind the oracle, $c=0.4$", fontsize=6.8, loc="left")

P = pd.read_csv(R / "entrada322_table.csv")
P = P[P.delta == 0.9].set_index("arm").efficiency
Q = pd.read_csv(R / "rev10_paired_random.csv", index_col=0)
c.axhline(0, color=INK, lw=0.6)
c.axvline(0, color=INK, lw=0.6)
for m, name in (("ql_std", "QL first"), ("ql_rt", "QL rand."), ("ucb", "UCB1"), ("pg", "PG"), ("pm", "PM"), ("ap", "AP"), ("etc", "ETC")):
    x0, y0 = P[f"{m}|success"], Q.gain[m]
    c.errorbar(x0, y0, yerr=Q.hw[m], fmt="o", color=BLUE, ms=3.5, lw=0.6, mec="white", mew=0.3)
    up = m == "ql_std"
    c.annotate(name, (x0, y0 + (1 if up else -1) * Q.hw[m]), xytext=(0, 2 if up else -2), textcoords="offset points", fontsize=5.2, color=INK, ha="center", va="bottom" if up else "top")
c.text(1.36, 0.04, "random choice", fontsize=5.0, color=INK, ha="right", va="bottom")
c.set_xlim(-0.06, 1.37)
c.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
c.set_xlabel("efficiency with a planted effect", labelpad=1)
c.set_ylabel("real task: gain over random")
c.set_ylim(-2.0, 0.45)
c.set_title("(c) DE learners at $D=20$", fontsize=6.8, loc="left")
for ax in (a, b, c):
    ax.grid(axis="y", color=GRID, lw=0.4)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
fig.tight_layout(pad=0.3, w_pad=0.9)
fig.savefig(ROOT / "cec" / "fig_cec_v17.pdf")
fig.savefig(ROOT / "results" / "_scratch_probe" / "fig_cec_v17.png", dpi=220)
print("cec/fig_cec_v17.pdf")
