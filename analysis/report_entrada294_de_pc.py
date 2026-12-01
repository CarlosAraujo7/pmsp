"""
analysis/report_entrada294_de_pc.py (Entrada 294, Ciclo 59)
===========================================================
Relatorio da auditoria do controle de parametros no DE/BBOB. Unidade: a FUNCAO (24); o ganho de um metodo numa funcao e' a media, sobre as instancias de teste 6-15, de (log10 do erro do controle aleatorio sobre a
grade de 12 pares, `randgrid`, menos o do metodo), em DECADAS (as 3 sementes de cada instancia sao promediadas antes). Testes: postos sinalizados (bilateral) sobre as 24 funcoes; contagens de funcoes com diferenca >= 0,1 decada.
Folga dinamica de cada funcao (medida SO' nos dados de AJUSTE): H_f = (media de log10 do erro do melhor par estatico) - (media do melhor dos 18 cronogramas), em decadas; positivo = um cronograma de pares e' melhor.
Escreve results/entrada294_report.txt, entrada294_gains.csv, entrada294_headroom.csv e entrada294_predictions.csv. Uso: python -m analysis.report_entrada294_de_pc
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results"
FUNS = list(range(1, 25))
THR = 0.1
ADAPT = ["jde", "jade", "shade"]
METHODS = ["randc", "default", "val_single", "mix_val", "sched_val", "jde", "jade", "shade"]


def signed_rank_p(x):
    x = np.asarray(x, float)
    return float(stats.wilcoxon(x).pvalue) if (x != 0).any() else 1.0


def main():
    test = pd.read_csv(R / "de_pc_test_entrada294.csv")
    grid = pd.read_csv(R / "de_pc_grid_tune_entrada294.csv")
    lad = pd.read_csv(R / "de_pc_ladder_tune_entrada294.csv")
    M = {tag: g.groupby(["fun", "inst"]).lg.mean().unstack() for tag, g in test.groupby("tag")}
    rand = M["randgrid"]
    G = pd.DataFrame({m: (rand - M[m]).mean(axis=1) for m in METHODS})
    G.to_csv(R / "entrada294_gains.csv")
    # folga dinamica no ajuste
    single_best = grid.groupby(["fun", "spec"]).lg.mean().groupby("fun").min()
    sched_best = pd.Series({f: lad[(lad.fun == f) & lad.spec.str.startswith('["sched"')].groupby("spec").lg.mean().min() for f in FUNS})
    H = (single_best - sched_best).reindex(FUNS)
    H.to_frame("headroom_tune").to_csv(R / "entrada294_headroom.csv")

    lines = [f"{'metodo':12s} {'ganho medio':>11s} {'mediana':>8s} {'#>=+0,1':>8s} {'#<=-0,1':>8s} {'p posto':>8s}"]
    for k in G.columns:
        g = G[k]
        lines.append(f"{k:12s} {g.mean():11.3f} {g.median():8.3f} {int((g >= THR).sum()):8d} {int((g <= -THR).sum()):8d} {signed_rank_p(g):8.4f}")
    lines.append("\ndiferencas por funcao (ganho do metodo menos o da referencia):")
    for ref in ("val_single", "sched_val"):
        for k in ["mix_val", "sched_val"] + ADAPT if ref == "val_single" else ADAPT:
            if k == ref:
                continue
            d = G[k] - G[ref]
            lines.append(f"{k:10s} contra {ref:10s} media {d.mean():+7.3f} mediana {d.median():+7.3f} | a favor de {k} (>=0,1): {int((d >= THR).sum()):2d}; a favor de {ref}: {int((d <= -THR).sum()):2d} | posto p = {signed_rank_p(d):.4f}")
    # escolhas
    ch = test[test.tag.isin(["val_single"])].groupby("fun").spec.first().map(lambda s: json.loads(s)[1])
    lines.append(f"\npares validados por funcao (indice na grade 0-11; 5 = padrao 0,5/0,9): {ch.value_counts().sort_index().to_dict()}")
    for fam in ADAPT:
        sp = test[test.tag == fam].groupby("fun").spec.first().map(lambda s: json.loads(s)[1])
        lines.append(f"hiperparametro escolhido de {fam}: {sp.value_counts().sort_index().to_dict()}")
    lines.append(f"folga dinamica no ajuste (decadas): media {H.mean():.3f}, mediana {H.median():.3f}, funcoes com >= 0,1: {int((H >= THR).sum())}")

    P = []

    def add(pid, prob, text, ok, detail):
        P.append(dict(id=pid, prob=prob, text=text, ok=int(bool(ok)), detail=detail))

    add("N1", 0.75, "o ganho medio do par estatico validado sobre o controle aleatorio sobre a grade e' pelo menos +0,20 decada", G.val_single.mean() >= 0.20, f"{G.val_single.mean():+.3f}")
    dsv = G.sched_val - G.val_single
    add("N2", 0.55, "o ganho medio do cronograma validado passa o do par validado em pelo menos 0,05 decada", dsv.mean() >= 0.05, f"{dsv.mean():+.3f}")
    n3 = int((dsv >= THR).sum())
    add("N3", 0.45, "em pelo menos 6 das 24 funcoes o cronograma validado passa o par validado em pelo menos 0,1 decada", n3 >= 6, f"{n3} funcoes")
    add("N4", 0.75, "o ganho medio do SHADE sobre o controle aleatorio e' pelo menos +0,20 decada", G.shade.mean() >= 0.20, f"{G.shade.mean():+.3f}")
    d5 = (G.shade - G.val_single).mean()
    add("N5", 0.40, "o ganho medio do SHADE passa o do par validado em pelo menos 0,10 decada", d5 >= 0.10, f"{d5:+.3f}")
    d6 = (G.shade - G.sched_val).mean()
    add("N6", 0.25, "o ganho medio do SHADE passa o do cronograma validado em pelo menos 0,10 decada", d6 >= 0.10, f"{d6:+.3f}")
    n7 = int(((G.shade - G.val_single) >= THR).sum())
    add("N7", 0.55, "em pelo menos 6 das 24 funcoes o SHADE passa o par validado em pelo menos 0,1 decada", n7 >= 6, f"{n7} funcoes")
    diff_adapt = (G.jde + G.jade + G.shade) / 3.0 - G.val_single
    rho = float(stats.spearmanr(H.values, diff_adapt.values).statistic)
    add("N8", 0.40, "a correlacao de Spearman entre a folga dinamica do ajuste e (ganho medio das tres regras adaptativas menos o do par validado) no teste e' pelo menos +0,30", (not np.isnan(rho)) and rho >= 0.30, f"{rho:+.3f}")
    add("N9", 0.60, "o ganho medio do SHADE e' pelo menos o do JADE menos 0,05 decada", G.shade.mean() >= G.jade.mean() - 0.05, f"SHADE {G.shade.mean():+.3f} contra JADE {G.jade.mean():+.3f}")
    add("N10", 0.65, "o ganho medio do jDE e' menor que o do SHADE", G.jde.mean() < G.shade.mean(), f"jDE {G.jde.mean():+.3f} contra SHADE {G.shade.mean():+.3f}")
    add("N11", 0.60, "o ganho medio do controle aleatorio continuo e' de no maximo 0,30 decada em valor absoluto", abs(G.randc.mean()) <= 0.30, f"{G.randc.mean():+.3f}")
    lines.append("\n===== PREVISOES =====")
    for p in P:
        lines.append(f"{p['id']:3s} ({int(round(100 * p['prob']))}%) {'OK  ' if p['ok'] else 'FALHOU'}  {p['text']}\n        {p['detail']}")
    lines.append(f"\nprevisoes confirmadas: {sum(p['ok'] for p in P)} de {len(P)}; probabilidade esperada: {sum(p['prob'] for p in P):.1f}")
    (R / "entrada294_report.txt").write_text("\n".join(lines), encoding="utf-8")
    pd.DataFrame(P).to_csv(R / "entrada294_predictions.csv", index=False)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
