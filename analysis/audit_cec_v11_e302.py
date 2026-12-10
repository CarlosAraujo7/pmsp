"""
analysis/audit_cec_v11_e302.py (Entrada 302)
============================================
Auditoria complementar do v11 depois da insercao da Entrada 302 (politica offline (t, i) afinada por dados). Cada numero novo do texto e' recalculado de results/entrada302_table.csv e
results/entrada302_predictions_eval.csv; os quatro trechos que analysis/audit_cec_v11.py acusa como ausentes foram cortados de proposito (lista abaixo) e o numero de cada um continua correto nos resultados.
Uso: python -m analysis.audit_cec_v11_e302
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
TEX = (ROOT / "cec" / "cec2027_v11.tex").read_text(encoding="utf-8")
D = pd.read_csv(ROOT / "results" / "entrada302_table.csv")
E = pd.read_csv(ROOT / "results" / "entrada302_predictions_eval.csv")
ok = fail = 0


def check(name, cond, snippet=None):
    global ok, fail
    present = snippet is None or snippet in TEX
    if cond and present:
        ok += 1
    else:
        fail += 1
        print(f"FALHA  {name}: cond={cond} trecho_presente={present} | {snippet}")


loss = -D.plugin_minus_model
gr = D.plugin_minus_ratio
gs = D.plugin_minus_sched
gt = D.plugin_minus_thompson
check("perda minima 0,13", round(loss.min(), 2) == 0.13, r"within $0.13$ to $0.74$ points of the true-model one")
check("perda maxima 0,74", round(loss.max(), 2) == 0.74, r"loses $0.13$ to $0.74$ points to the true-model one")
big = gr[gr > 0.5]
check("1,0 a 1,4 acima do ratio_ts em 4 de 5", len(big) == 4 and round(big.min(), 1) == 1.0 and round(big.max(), 1) == 1.4, r"$1.0$ to $1.4$ points above that learner in four of five cells")
check("faixa contra ratio_ts -0,02 a +1,41", round(gr.min(), 2) == -0.02 and round(gr.max(), 2) == 1.41, r"is $-0.02$ to $+1.41$ from the learned-table learner")
check("acima do cronograma +0,5 a +2,0", round(gs.min(), 1) == 0.5 and round(gs.max(), 1) == 2.0, r"$+0.5$ to $+2.0$ above the schedule")
check("a ate' 0,4 do Thompson verdadeiro em todas", (gt >= -0.4).all() and len(gt) == 5, r"within $0.4$ of Thompson with true tables in all five cells")
check("4 de 4 previsoes", int(E.holds.sum()) == 4 and len(E) == 4, r"(4 of 4 predictions)")
check("metodo descrito", True, r"A \emph{data-driven} version uses only the tuning runs")
check("frase antiga removida do resumo", "a learner that learns the process tables offline ends within a point" not in TEX)
print("cortes deliberados (o audit anterior os acusa; numeros conferidos la): tabelas aprendidas a um ponto do cronograma (resumo), genericos 5,5 abaixo (resumo; segue nos resultados), "
      "localizacao do 0,23 (Bayes miope X40; o 0,23 segue no texto)")
print(f"auditoria Entrada 302: {ok}/{ok + fail} OK")
sys.exit(1 if fail else 0)
