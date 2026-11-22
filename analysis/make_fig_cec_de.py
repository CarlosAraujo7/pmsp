"""
analysis/make_fig_cec_de.py (Entradas 289 e 291)
==================================================
Figura do hospedeiro de evolucao diferencial do rascunho v8 do artigo do CEC (cec/fig_cec_de.pdf; gitignored como as outras fig_cec*.pdf). Painel (a): ganho sobre o aleatorio, em decadas do erro final, por funcao BBOB
(ordenadas pelo ganho da estrategia validada): a validada, o Q-Learning com desempate aleatorio e o UCB1 com o credito por sucesso, e o Q-Learning com o credito alinhado (log_incumbent). Painel (b): participacao das decisoes de cada
aprendiz na estrategia validada, por credito. Fontes: results/entrada289_cells.csv, de_test_base_entrada289.csv, de_credit_learn_entrada291.csv, entrada291_summary.csv. Uso: python -m analysis.make_fig_cec_de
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

G = pd.read_csv(R / "entrada289_cells.csv").set_index("fun")
base = pd.read_csv(R / "de_test_base_entrada289.csv")
cred = pd.read_csv(R / "de_credit_learn_entrada291.csv")
rnd = base[base.method == "rand"].groupby(["fun", "inst"]).lg.mean()
ql_log = cred[(cred.credit == "log_incumbent") & (cred.method == "ql_rt")].groupby(["fun", "inst"]).lg.mean()
g_log = (rnd - ql_log).groupby(level=0).mean()
S = pd.read_csv(R / "entrada291_summary.csv")

order = list(G.sort_values("gain_val", ascending=False).index)
x = np.arange(len(order))
fig, (a, b) = plt.subplots(1, 2, figsize=(7.16, 2.35), gridspec_kw={"width_ratios": [1.75, 1.0], "wspace": 0.22})

a.axhspan(-0.05, 0.05, color="0.85", lw=0)
a.axhline(0, color="0.4", lw=0.5)
a.plot(x, G.loc[order, "gain_val"], "o", color="black", ms=3.2, label="validated strategy")
a.plot(x, G.loc[order, "g_ql_rt"], "s", color="#1f77b4", ms=2.8, label="QL (random ties), success credit")
a.plot(x, G.loc[order, "g_ucb"], "^", color="#d95f02", ms=3.0, label="UCB1, success credit")
a.plot(x, g_log.loc[order], "s", mfc="none", mec="#1f77b4", ms=3.2, mew=0.7, label="QL (random ties), log-incumbent credit")
a.set_yscale("symlog", linthresh=0.1)
a.set_ylim(-6, 12)
a.set_xticks(x)
a.set_xticklabels([f"f{f}" for f in order], rotation=90, fontsize=5.2)
a.set_ylabel("gain over random choice (decades)")
a.set_title("(a)", loc="left", fontsize=7)
a.legend(loc="upper right", bbox_to_anchor=(0.995, 0.99), fontsize=5.2, frameon=False, handletextpad=0.3, borderaxespad=0.1, labelspacing=0.25)

learners = ["ql_std", "ql_rt", "ucb", "pg", "pm", "ap", "etc"]
names = ["QL first", "QL rand.", "UCB1", "PG", "PM", "AP", "ETC"]
cols = {"success": "#7f7f7f", "log_incumbent": "#1f77b4", "rel_incumbent": "#d95f02"}
labs = {"success": "success rate", "log_incumbent": "log-incumbent", "rel_incumbent": "rel. incumbent"}
w = 0.26
for i, c in enumerate(["success", "log_incumbent", "rel_incumbent"]):
    v = [float(S[(S.credito == c) & (S.aprendiz == m)].na_validada.iloc[0]) for m in learners]
    b.bar(np.arange(len(learners)) + (i - 1) * w, v, w, color=cols[c], label=labs[c], lw=0)
b.axhline(0.2, color="black", ls="--", lw=0.6)
b.set_xticks(np.arange(len(learners)))
b.set_xticklabels(names, rotation=35, ha="right", fontsize=5.6)
b.set_ylabel("share of decisions on the validated strategy")
b.set_ylim(0, 0.36)
b.set_title("(b)", loc="left", fontsize=7)
b.legend(loc="upper right", fontsize=5.4, frameon=False, handlelength=1.0, handletextpad=0.3, borderaxespad=0.2)
fig.savefig(ROOT / "cec" / "fig_cec_de.pdf", bbox_inches="tight")
print("cec/fig_cec_de.pdf written")
