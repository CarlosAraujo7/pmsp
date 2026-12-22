"""
analysis/make_fig_cec_v12.py (Entradas 300 e 301)
=================================================
Figura do rascunho v11 (cec/fig_cec_v12.pdf; gitignored como as outras fig_cec*.pdf):
(a) a escada de informacao do laboratorio com qualidade oculta: nivel final menos o cronograma de tempo exato (pontos de n), por celula; degraus exatos (melhor (t, i) offline, otimo bayesiano B*, oraculo informado)
    e aprendizes simulados (Thompson e Bayes miope com a estrutura verdadeira, Thompson com tabelas aprendidas); os genericos ficam fora da escala (anotados).
(b) o potencial de dois lados da selecao de estrategias do DE (politicas de dois segmentos): por funcao, o intervalo [limite inferior, limite superior] em decadas e o ganho da politica offline com realimentacao de
    estado; funcoes ordenadas pelo limite superior.
Fontes: results/entrada300_table.csv, entrada305_table_main.csv (KG, Entrada 305), entrada300_x400_schedule_fix.json, entrada301_per_function.csv.   Uso: python -m analysis.make_fig_cec_v12
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results"
plt.rcParams.update({"font.size": 6.5, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5, "font.family": "serif"})
BLUE, ORANGE, AQUA, YELLOW, INK, GRID = "#257de0", "#f47230", "#00b894", "#f2a600", "#222222", "#d9d9d9"

T = pd.read_csv(R / "entrada300_table.csv").set_index("cell")
T.loc["X400", "sched_exact"] = json.loads((R / "entrada300_x400_schedule_fix.json").read_text())["best_schedule"]
P = pd.read_csv(R / "entrada301_per_function.csv")
K = pd.read_csv(R / "entrada305_table_main.csv").set_index("cell")
for col in ("kg_true", "kg_fit3"):
    T[col] = K[col]

fig, (a, b) = plt.subplots(1, 2, figsize=(7.16, 1.95), gridspec_kw=dict(width_ratios=[1.0, 1.35]))
cells = ["X10", "X25", "X40", "XN200", "X400"]
lab = ["$n{=}100$\n$c{=}0.10$", "$n{=}100$\n$c{=}0.25$", "$n{=}100$\n$c{=}0.40$", "$n{=}200$\n$c{=}0.40$", "$n{=}400$\n$c{=}0.40$"]
x = np.arange(len(cells))
d = lambda col: np.array([T.loc[c, col] - T.loc[c, "sched_exact"] for c in cells])
a.axhline(0, color=INK, lw=0.6)
for col, name, ls, mk in (("informed", "oracle (knows $q$)", ":", "D"), ("bstar", "Bayes-optimal $B^*$", "--", "s"), ("ti", "best offline $(t,i)$", "-", "o")):
    a.plot(x, d(col), ls=ls, color=INK, lw=0.9, marker=mk, ms=3.2, mfc="white" if mk != "o" else INK, label=name, zorder=3)
off = 0.11
for k, (col, name, colr, mk) in enumerate((("thompson_ideal", "Thompson (true tables)", BLUE, "^"), ("myopic_ideal", "Bayes-myopic (true tables)", ORANGE, "v"), ("ratio_ts", "Thompson (learned tables)", AQUA, "P"), ("kg_true", "knowledge gradient (true model)", "#c2185b", "*"), ("kg_fit3", "knowledge gradient (fitted model)", "#7b1fa2", "X"))):
    a.scatter(x + (k - 2) * off, d(col), color=colr, marker=mk, s=(30 if mk == "*" else 16), edgecolor="white", linewidth=0.5, label=name, zorder=4)
a.set_xticks(x)
a.set_xticklabels(lab, fontsize=5.6)
a.set_ylabel("final level minus time schedule (points)")
a.set_ylim(-1.0, 7.2)
a.grid(axis="y", color=GRID, lw=0.4)
gen = [max(T.loc[c, "ctx_ts"], T.loc[c, "ctx_eb"]) - T.loc[c, "sched_exact"] for c in cells]
a.text(0.02, 0.03, f"generic contextual learners: {min(gen):.1f} to {max(gen):.1f} (off scale)", transform=a.transAxes, fontsize=5.4, color=INK)
a.set_title("(a) laboratory: the information ladder", fontsize=6.8, loc="left")
a.legend(fontsize=4.9, frameon=False, ncol=2, loc="upper left", handlelength=2.2, columnspacing=0.8, borderaxespad=0.1)
for s in ("top", "right"):
    a.spines[s].set_visible(False)

Q = P.sort_values(["phi_up", "fun"], ascending=[False, True]).reset_index(drop=True)
xs = np.arange(len(Q))
lo = np.clip(Q.phi_lo.to_numpy(), -0.6, None)
b.axhline(0, color=INK, lw=0.6)
b.axhspan(-0.1, 0.1, color=GRID, alpha=0.6, lw=0, label="margin $\\pm0.1$")
b.vlines(xs, lo, Q.phi_up, color=BLUE, lw=1.6, label="potential: [lower, upper] bound", zorder=3)
b.scatter(xs, Q.phi_up, color=BLUE, marker="_", s=30, zorder=3)
clipped = Q.phi_lo.to_numpy() < -0.6
b.scatter(xs[clipped], lo[clipped], color=BLUE, marker="v", s=10, zorder=3)
b.scatter(xs, Q.sf_gain, color=ORANGE, marker="o", s=9, edgecolor="white", linewidth=0.4, label="offline state-feedback policy", zorder=4)
b.set_xticks(xs)
b.set_xticklabels([f"f{int(f)}" for f in Q.fun], fontsize=4.8, rotation=90)
b.set_ylabel("decades beyond the validated policy")
b.set_ylim(-0.65, 2.5)
nfloor = int(((P.V <= -7.999) & (P.phi_up <= 1e-9)).sum())
b.text(0.99, 0.62, f"{nfloor} functions: validated policy\nat the error floor, no potential", transform=b.transAxes, fontsize=5.4, ha="right", color=INK)
b.set_title("(b) DE strategy selection: two-sided potential (two-segment policies)", fontsize=6.8, loc="left")
b.legend(fontsize=5.0, frameon=False, loc="upper right")
for s in ("top", "right"):
    b.spines[s].set_visible(False)
fig.tight_layout(pad=0.3, w_pad=1.0)
fig.savefig(ROOT / "cec" / "fig_cec_v12.pdf")
fig.savefig(ROOT / "results" / "_scratch_probe" / "fig_cec_v12.png", dpi=220)
print("cec/fig_cec_v12.pdf")
