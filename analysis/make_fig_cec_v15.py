"""
analysis/make_fig_cec_v15.py (Entradas 300, 305, 318, 319, 320, 321, 322): cec/fig_cec_v15.pdf
(a) escada de memoria do laboratorio, nivel final menos o melhor cronograma; (b) limite superior de O - V(t,i), em niveis, contra n (escala log), por tamanho de sondagem;
(c) os aprendizes do DE em D = 20: eficiencia no controle com efeito plantado contra o ganho na tarefa real sobre a estrategia agregada.
Uso: python -m analysis.make_fig_cec_v15
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis.make_tables_cec_v15 import ladder

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results"
plt.rcParams.update({"font.size": 6.5, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5, "font.family": "serif", "mathtext.fontset": "dejavuserif"})
BLUE, ORANGE, AQUA, PINK, INK, GRID = "#257de0", "#f47230", "#00a383", "#c2185b", "#222222", "#d9d9d9"
fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.16, 2.05), gridspec_kw=dict(width_ratios=[1.25, 1.0, 1.0]))

E = ladder()
T = pd.read_csv(R / "entrada300_table.csv").set_index("cell")
K = pd.read_csv(R / "entrada321_kg_precise.csv").set_index("cell")
cells = list(E.index)
x = np.arange(len(cells))
a.axhline(0, color=INK, lw=0.6)
a.text(4.42, 0.1, "$V(t)$", fontsize=5.4, ha="right", va="bottom")
for col, name, ls, mk in (("O", "oracle $O$", ":", "D"), ("B", "whole history $B^*$", "--", "s"), ("Vti", "time and level $V(t,i)$", "-", "o"), ("Vi", "level only $V(i)$", "-.", "^")):
    a.plot(x, E[col] - E.Vt, ls=ls, color=INK, lw=0.8, marker=mk, ms=3, mfc=INK if mk == "o" else "white", label=name, zorder=3)
for col, name, colr, mk, dx in (("thompson_ideal", "Thompson", BLUE, "v", -0.16), ("myopic_ideal", "Bayes-myopic", ORANGE, "P", 0.16)):
    a.scatter(x + dx, T.loc[cells, col] - E.Vt, color=colr, marker=mk, s=15, edgecolor="white", linewidth=0.4, label=name, zorder=4)
a.scatter(x, K.loc[cells, "kg"] - E.Vt, color=PINK, marker="*", s=34, edgecolor="white", linewidth=0.4, label="knowledge gradient", zorder=5)
a.set_xticks(x)
a.set_xticklabels(["100\n0.10", "100\n0.25", "100\n0.40", "200\n0.40", "400\n0.40"], fontsize=5.8)
a.set_xlabel("$n$ (top) and $c=T/n^2$ (bottom)", labelpad=1)
a.set_ylabel("points above $V(t)$")
a.set_ylim(-3.8, 10.4)
a.set_yticks([-2, 0, 2, 4, 6, 8, 10])
a.legend(fontsize=4.9, frameon=False, ncol=2, loc="upper left", handlelength=2.4, columnspacing=0.8, borderaxespad=0.1)
a.set_title("(a) laboratory: the memory ladder", fontsize=6.8, loc="left")

G = pd.read_csv(R / "entrada319_rate.csv")
for C, colr in ((1.0, ORANGE), (2.0, AQUA), (4.0, BLUE)):
    for cc, ls in ((0.10, ":"), (0.25, "--"), (0.40, "-")):
        g = G[(G.C == C) & np.isclose(G.c, cc)].sort_values("n")
        b.plot(g.n, g.gap_levels, ls=ls, color=colr, lw=1.0, marker="o", ms=2, label=f"$C={C:.0f}$" if cc == 0.40 else None)
b.plot([], [], ls=" ", label=" ")
for cc, ls in ((0.10, ":"), (0.25, "--"), (0.40, "-")):
    b.plot([], [], color=INK, lw=0.8, ls=ls, label=f"$c={cc:.2f}$")
b.set_xscale("log")
b.set_xticks([100, 200, 400, 800, 1600, 3200])
b.set_xticklabels(["100", "200", "400", "800", "1600", "3200"], fontsize=5.8)
b.minorticks_off()
b.set_ylim(0, 18)
b.set_xlabel("$n$ (log scale)", labelpad=1)
b.set_ylabel("levels")
b.legend(fontsize=4.9, frameon=False, ncol=2, loc="upper left", handlelength=2.0, columnspacing=0.8, borderaxespad=0.1)
b.set_title("(b) upper bound of $O-V(t,i)$", fontsize=6.8, loc="left")

P = pd.read_csv(R / "entrada322_table.csv")
P = P[P.delta == 0.9].set_index("arm").efficiency
Q = pd.read_csv(R / "entrada320_table.csv").set_index("method")
c.axhline(0, color=INK, lw=0.6)
c.axvline(0, color=INK, lw=0.6)
for credit, name, colr, mk in (("success", "success rate", BLUE, "o"), ("log_incumbent", "incumbent, log", ORANGE, "s"), ("rel_incumbent", "incumbent, relative", AQUA, "^")):
    ms = ["ql_std", "ql_rt", "ucb", "pg", "pm", "ap", "etc"]
    key = [m if credit == "success" else f"{m}|{credit}" for m in ms]
    c.errorbar([P[f"{m}|{credit}"] for m in ms], Q.over_PS[key], yerr=Q.hw_PS[key], fmt=mk, color=colr, ms=3, lw=0.4, mec="white", mew=0.3, label=name)
c.set_xlabel("efficiency with a planted effect", labelpad=1)
c.set_ylabel("real-task gain (decades)")
c.set_ylim(-3.6, 1.0)
c.legend(fontsize=4.9, frameon=False, loc="lower left", title="credit", title_fontsize=4.9, borderaxespad=0.1)
c.set_title("(c) DE learners at $D=20$", fontsize=6.8, loc="left")
for ax in (a, b, c):
    ax.grid(axis="y", color=GRID, lw=0.4)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
fig.tight_layout(pad=0.3, w_pad=0.9)
fig.savefig(ROOT / "cec" / "fig_cec_v15.pdf")
fig.savefig(ROOT / "results" / "_scratch_probe" / "fig_cec_v15.png", dpi=220)
print("cec/fig_cec_v15.pdf")
