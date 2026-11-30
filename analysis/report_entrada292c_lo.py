"""
analysis/report_entrada292c_lo.py (Entrada 292c)
================================================
Analise PAREADA (a qualidade oculta e o nivel inicial de cada execucao sao os mesmos em todos os metodos; a diferenca por execucao tem a variancia da qualidade oculta cancelada) do prêmio offline
(cronograma validado menos aprendiz) na serie de escala com qualidade oculta (n = 100, 200, 400, 800, 1600) e as previsoes W1-W4 da Entrada 292c. Escreve results/entrada292c_report.txt,
entrada292c_premium.csv e entrada292c_predictions.csv. Uso: python -m analysis.report_entrada292c_lo
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results"
Z, M = 1.645, 0.5
SERIES = [("X40", 100), ("XN200", 200), ("X400", 400), ("X800", 800), ("X1600", 1600)]
LEARN = ["ap_def", "ap_tuned", "pm_def", "grg_tuned", "pg_tuned"]


def pair(cell, a, b):
    z = np.load(R / f"entrada292_lo_runs_{cell}.npz")
    d = z[a].astype(np.float64) - z[b].astype(np.float64)
    return float(d.mean()), float(Z * d.std(ddof=1) / np.sqrt(len(d))), len(d)


def main():
    ex = pd.concat([pd.read_csv(R / f) for f in ("entrada292_lo_exact.csv", "entrada292b_lo_exact.csv")]).set_index("cell")
    e16 = pd.read_csv(R / "entrada292c_lo_exact.csv").set_index("cell")
    ex = pd.concat([ex, e16])
    lines, rows = [], []
    lines.append("premio offline PAREADO = cronograma validado - aprendiz (pontos de n), IC90; captura = (media - aleatorio exato) / (oraculo informado exato - aleatorio exato)")
    for cell, n in SERIES:
        S = pd.read_csv(R / f"entrada292_lo_{cell}_summary.csv").set_index("method")
        head = float(ex.loc[cell, "dyn_informed"] - ex.loc[cell, "rand"])
        out = []
        for m in LEARN:
            if m not in S.index:
                continue
            d, h, N = pair(cell, "sched_val", m)
            cap = (float(S.loc[m, "mean"]) - float(ex.loc[cell, "rand"])) / head
            rows.append(dict(cell=cell, n=n, learner=m, premium=d, half_ci90=h, capture=cap, sched_capture=(float(S.loc["sched_val", "mean"]) - float(ex.loc[cell, "rand"])) / head, N=N))
            out.append(f"{m}: premio {d:+.2f}±{h:.2f} cap {cap:.3f}")
        lines.append(f"{cell:6s} n={n:5d} cronograma cap {(float(S.loc['sched_val', 'mean']) - float(ex.loc[cell, 'rand'])) / head:.3f} | " + " | ".join(out))
    df = pd.DataFrame(rows)
    df.to_csv(R / "entrada292c_premium.csv", index=False)
    P = []

    def add(pid, prob, text, ok, detail):
        P.append(dict(id=pid, prob=prob, text=text, ok=int(bool(ok)), detail=detail))

    def row(cell, m):
        return df[(df.cell == cell) & (df.learner == m)].iloc[0]

    a16, a8 = row("X1600", "ap_def"), row("X800", "ap_def")
    add("W1", 0.50, "em X1600 o premio offline pareado (cronograma menos AP padrao) tem limite superior do IC90 abaixo de 0,5 (o AP alcanca o cronograma dentro da margem)", a16.premium + a16.half_ci90 < M, f"{a16.premium:+.2f}±{a16.half_ci90:.2f}")
    add("W2", 0.60, "o premio offline pareado do AP padrao em X1600 e' pelo menos 0,2 menor que o de X800", a8.premium - a16.premium >= 0.2, f"X800 {a8.premium:+.2f}; X1600 {a16.premium:+.2f}")
    g16 = row("X1600", "grg_tuned")
    add("W3", 0.55, "a captura do GRG ajustado em X1600 e' >= 0,55", g16.capture >= 0.55, f"{g16.capture:.3f} (X800 {row('X800', 'grg_tuned').capture:.3f})")
    add("W4", 0.30, "em X1600 o AP padrao vence o cronograma validado alem da margem (premio pareado < -0,5, limite inferior)", a16.premium + a16.half_ci90 < -M, f"{a16.premium:+.2f}±{a16.half_ci90:.2f}")
    lines.append("\n===== PREVISOES =====")
    for p in P:
        lines.append(f"{p['id']:3s} ({int(round(100 * p['prob']))}%) {'OK  ' if p['ok'] else 'FALHOU'}  {p['text']}\n        {p['detail']}")
    lines.append(f"\nprevisoes confirmadas: {sum(p['ok'] for p in P)} de {len(P)}; probabilidade esperada: {sum(p['prob'] for p in P):.1f}")
    (R / "entrada292c_report.txt").write_text("\n".join(lines), encoding="utf-8")
    pd.DataFrame(P).to_csv(R / "entrada292c_predictions.csv", index=False)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
