"""
analysis/report_entrada294c_dist.py (Entrada 294c, Ciclo 59: controle do espaco de acoes)
==========================================================================================
Separa o valor da ADAPTACAO online do valor de amostrar parametros por individuo de uma distribuicao (o espaco de acoes mais rico de JADE e SHADE): compara o competidor offline `val_dist` (distribuicao estatica validada por funcao;
pmsp/de_pc_dist.py) com o par validado e com as regras adaptativas. Ganho de uma funcao = media, sobre as instancias de teste 6-15, de (log10 do erro do controle aleatorio sobre a grade da Entrada 294, `randgrid`, menos o do metodo),
em decadas, como em analysis/report_entrada294_de_pc.py (unidade = a funcao). Le results/de_pc_test_entrada294.csv (o controle aleatorio), results/entrada294_gains.csv e results/de_pc_dist_test_entrada294c.csv.
Escreve results/entrada294c_report.txt, entrada294c_gains.csv e entrada294c_predictions.csv. Uso: python -m analysis.report_entrada294c_dist
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results"
FUNS = list(range(1, 25))
THR = 0.1


def signed_rank_p(x):
    x = np.asarray(x, float)
    return float(stats.wilcoxon(x).pvalue) if (x != 0).any() else 1.0


def main():
    test = pd.read_csv(R / "de_pc_test_entrada294.csv")
    dist = pd.read_csv(R / "de_pc_dist_test_entrada294c.csv")
    G = pd.read_csv(R / "entrada294_gains.csv", index_col=0)
    rand = test[test.tag == "randgrid"].groupby(["fun", "inst"]).lg.mean().unstack()
    dm = dist[dist.tag == "val_dist"].groupby(["fun", "inst"]).lg.mean().unstack()
    gd = (rand - dm).mean(axis=1).reindex(FUNS)
    G2 = G.copy()
    G2["val_dist"] = gd
    G2.to_csv(R / "entrada294c_gains.csv")
    lines = [f"{'metodo':11s} {'ganho medio':>11s} {'mediana':>8s} {'#>=+0,1':>8s} {'#<=-0,1':>8s} {'p posto':>8s}"]
    for k in ["val_single", "sched_val", "val_dist", "jde", "jade", "shade"]:
        g = G2[k]
        lines.append(f"{k:11s} {g.mean():11.3f} {g.median():8.3f} {int((g >= THR).sum()):8d} {int((g <= -THR).sum()):8d} {signed_rank_p(g):8.4f}")
    lines.append("\ndiferencas por funcao (ganho do metodo menos o da referencia):")
    for k, ref in (("val_dist", "val_single"), ("shade", "val_dist"), ("jade", "val_dist"), ("jde", "val_dist"), ("shade", "val_single")):
        d = G2[k] - G2[ref]
        lines.append(f"{k:9s} contra {ref:10s} media {d.mean():+7.3f} mediana {d.median():+7.3f} | a favor de {k} (>=0,1): {int((d >= THR).sum()):2d}; a favor de {ref}: {int((d <= -THR).sum()):2d} | posto p = {signed_rank_p(d):.4f}")
    S = [int(f) for f in G.index[(G.shade - G.val_single) >= 0.25]]
    lines.append(f"funcoes em que o SHADE passou o par validado em >= 0,25 decada na Entrada 294: {S}; val_dist menos par validado nelas: " + ", ".join(f"f{f} {G2.val_dist[f] - G2.val_single[f]:+.2f}" for f in S))
    P = []

    def add(pid, prob, text, ok, detail):
        P.append(dict(id=pid, prob=prob, text=text, ok=int(bool(ok)), detail=detail))

    d1 = (G2.val_dist - G2.val_single).mean()
    add("O1", 0.60, "o ganho medio da distribuicao estatica validada passa o do par validado em pelo menos 0,10 decada", d1 >= 0.10, f"{d1:+.3f}")
    d2 = (G2.shade - G2.val_dist).mean()
    add("O2", 0.65, "o ganho medio do SHADE passa o da distribuicao estatica validada em menos de 0,10 decada (a adaptacao soma menos de 0,1 alem da diversidade)", d2 < 0.10, f"{d2:+.3f}")
    n3 = int(((G2.shade - G2.val_dist) >= THR).sum())
    add("O3", 0.45, "em pelo menos 6 das 24 funcoes o SHADE passa a distribuicao estatica validada em pelo menos 0,1 decada", n3 >= 6, f"{n3} funcoes")
    d4 = (G2.jade - G2.val_dist).mean()
    add("O4", 0.60, "o ganho medio do JADE nao passa o da distribuicao estatica validada em 0,10 decada ou mais", d4 < 0.10, f"{d4:+.3f}")
    n5 = int(sum(1 for f in S if G2.val_dist[f] - G2.val_single[f] >= THR))
    add("O5", 0.50, "em pelo menos 4 das funcoes em que o SHADE passou o par validado em >= 0,25 decada (conjunto definido pelos dados da Entrada 294, post hoc), a distribuicao estatica validada tambem passa o par validado em >= 0,1",
        n5 >= 4 and len(S) >= 4, f"{n5} de {len(S)}")
    lines.append("\n===== PREVISOES =====")
    for p in P:
        lines.append(f"{p['id']:3s} ({int(round(100 * p['prob']))}%) {'OK  ' if p['ok'] else 'FALHOU'}  {p['text']}\n        {p['detail']}")
    lines.append(f"\nprevisoes confirmadas: {sum(p['ok'] for p in P)} de {len(P)}; probabilidade esperada: {sum(p['prob'] for p in P):.1f}")
    (R / "entrada294c_report.txt").write_text("\n".join(lines), encoding="utf-8")
    pd.DataFrame(P).to_csv(R / "entrada294c_predictions.csv", index=False)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
