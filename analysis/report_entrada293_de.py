"""
analysis/report_entrada293_de.py (Entrada 293, Ciclo 58)
========================================================
Relatorio da escada de politicas e dos aprendizes ajustados por funcao no DE/BBOB. Unidade: a FUNCAO (24); o ganho de um metodo numa funcao e' a media, sobre as instancias de teste 6-15, de
(log10 do erro do controle aleatorio da Entrada 289 menos o do metodo), em DECADAS (as 3 sementes de cada instancia sao promediadas antes; o aleatorio e' o da Entrada 289). Testes: postos
sinalizados (bilateral) sobre as 24 diferencas; contagens de funcoes com diferenca >= 0,1 decada. Escreve results/entrada293_report.txt, entrada293_gains.csv, entrada293_predictions.csv.
Uso: python -m analysis.report_entrada293_de
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results"
FUNS = list(range(1, 25))
FAMILIES = ["ql_rt", "ucb", "pg", "pm", "ap", "ql_rt_rel", "ucb_rel", "pg_rel", "pm_rel", "ap_rel", "grg_success", "grg_rel", "swucb_success", "swucb_rel"]
THR = 0.1


def inst_means(df, tagcol=None):
    """{metodo: DataFrame funcao x instancia com a media (sobre sementes) do lg}."""
    out = {}
    key = tagcol or "method"
    for m, g in df.groupby(key):
        out[m] = g.groupby(["fun", "inst"]).lg.mean().unstack()
    return out


def main():
    base = pd.read_csv(R / "de_test_base_entrada289.csv")
    tune = pd.read_csv(R / "de_tune_entrada289.csv")
    lt = pd.read_csv(R / "de_ladder_test_entrada293.csv")
    ln = pd.read_csv(R / "de_learn_test_entrada293.csv")
    B = inst_means(base)
    LT = inst_means(lt, "tag")
    LN = inst_means(ln, "tag")
    rand = B["rand"]
    arm_tune = tune.groupby(["fun", "method"]).lg.mean().unstack()
    val_arm = arm_tune.idxmin(axis=1)
    gains = {}                      # nome -> Series de ganho por funcao (decadas)
    paired = {}                     # nome -> DataFrame funcao x instancia do lg do metodo (para diferencas entre metodos)

    def reg(name, frame):
        paired[name] = frame
        gains[name] = (rand - frame).mean(axis=1)

    reg("validated_single", pd.DataFrame({f: B[val_arm[f]].loc[f] for f in FUNS}).T)
    reg("mix_val", LT["mix_val"])
    reg("sched_val", LT["sched_val"])
    for k in FAMILIES:
        reg(k, LN[k])
    # estatica agrupada (sem rotulo de classe): a acao de melhor media no ajuste sobre as 24 funcoes
    pooled = int(arm_tune.mean(axis=0).values.argmin())
    reg("pooled_single", B[f"arm{pooled}"])
    G = pd.DataFrame(gains)
    G.to_csv(R / "entrada293_gains.csv")
    lines = [f"acao agrupada (sem rotulo): arm{pooled}; acoes validadas por funcao: {val_arm.value_counts().to_dict()}"]
    lines.append(f"{'metodo':16s} {'ganho medio':>11s} {'mediana':>8s} {'#>=+0,1':>8s} {'#<=-0,1':>8s} {'p posto':>8s}")
    for k in G.columns:
        g = G[k]
        p = stats.wilcoxon(g).pvalue if (g != 0).any() else 1.0
        lines.append(f"{k:16s} {g.mean():11.3f} {g.median():8.3f} {int((g >= THR).sum()):8d} {int((g <= -THR).sum()):8d} {p:8.4f}")
    lines.append("\ndiferencas por funcao contra a acao unica validada (ganho do metodo menos o da acao):")
    for k in ["mix_val", "sched_val"] + FAMILIES:
        d = G[k] - G["validated_single"]
        p = stats.wilcoxon(d).pvalue if (d != 0).any() else 1.0
        lines.append(f"{k:16s} media {d.mean():+7.3f} mediana {d.median():+7.3f} | a favor do metodo (>=0,1): {int((d >= THR).sum()):2d}; a favor da acao: {int((d <= -THR).sum()):2d} | posto p = {p:.4f}")
    P = []

    def add(pid, prob, text, ok, detail):
        P.append(dict(id=pid, prob=prob, text=text, ok=int(bool(ok)), detail=detail))

    dm = (G["mix_val"] - G["validated_single"]).mean()
    ds = (G["sched_val"] - G["validated_single"]).mean()
    add("L1", 0.40, "o ganho medio da mistura validada passa o da acao unica validada em pelo menos 0,05 decada", dm >= 0.05, f"{dm:+.3f}")
    add("L2", 0.50, "o ganho medio do cronograma validado passa o da acao unica validada em pelo menos 0,10 decada", ds >= 0.10, f"{ds:+.3f}")
    n3 = int(((G["sched_val"] - G["validated_single"]) >= THR).sum())
    add("L3", 0.35, "em pelo menos 8 das 24 funcoes o cronograma validado passa a acao unica validada em pelo menos 0,1 decada", n3 >= 8, f"{n3} funcoes")
    mx = max((G[k].mean(), k) for k in FAMILIES)
    add("L4", 0.75, "nenhum dos catorze aprendizes ajustados tem ganho medio sobre o aleatorio acima de +0,10 decada", mx[0] <= 0.10, f"maior {mx[0]:+.3f} ({mx[1]})")
    cnt = {k: int(((G["validated_single"] - G[k]) >= THR).sum()) for k in FAMILIES}
    add("L5", 0.70, "para cada um dos catorze aprendizes ajustados, a acao unica validada o vence (por pelo menos 0,1 decada) em pelo menos 18 das 24 funcoes", all(v >= 18 for v in cnt.values()), f"{cnt}")
    pairs = [("ql_rt", "ql_rt_rel"), ("ucb", "ucb_rel"), ("pg", "pg_rel"), ("pm", "pm_rel"), ("ap", "ap_rel"), ("grg_success", "grg_rel"), ("swucb_success", "swucb_rel")]
    better = [b for a, b in pairs if G[b].mean() > G[a].mean()]
    add("L6", 0.60, "o credito alinhado praticavel (rel_incumbent) tem ganho medio maior que o credito por sucesso em pelo menos 4 das 7 familias", len(better) >= 4,
        f"{len(better)} familias: " + "; ".join(f"{b} {G[b].mean():+.3f} contra {a} {G[a].mean():+.3f}" for a, b in pairs))
    add("L7", 0.70, "a acao unica agrupada (sem rotulo de funcao) tem ganho medio negativo sobre o aleatorio", G["pooled_single"].mean() < 0, f"{G['pooled_single'].mean():+.3f}")
    lab = (G["validated_single"] - G["pooled_single"]).mean()
    add("L8", 0.90, "o rotulo da funcao vale pelo menos 1 decada em media (acao validada por funcao menos a agrupada)", lab >= 1.0, f"{lab:+.3f}")
    d9 = (G["sched_val"] - G["validated_single"]).max()
    add("L9", 0.40, "em pelo menos uma funcao o cronograma validado passa a acao unica validada em pelo menos 1 decada", d9 >= 1.0, f"maior {d9:+.3f} (funcao {int((G['sched_val'] - G['validated_single']).idxmax())})")
    lines.append("\n===== PREVISOES =====")
    for p in P:
        lines.append(f"{p['id']:3s} ({int(round(100 * p['prob']))}%) {'OK  ' if p['ok'] else 'FALHOU'}  {p['text']}\n        {p['detail']}")
    lines.append(f"\nprevisoes confirmadas: {sum(p['ok'] for p in P)} de {len(P)}; probabilidade esperada: {sum(p['prob'] for p in P):.1f}")
    (R / "entrada293_report.txt").write_text("\n".join(lines), encoding="utf-8")
    pd.DataFrame(P).to_csv(R / "entrada293_predictions.csv", index=False)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
