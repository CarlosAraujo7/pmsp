"""
analysis/lo_exact_entrada292c.py (Entrada 292c)
===============================================
Valores EXATOS minimos da celula X1600 (n = 1600, c = 0,40, qualidade oculta q em {0,3; 1; 3}): aleatorio, bracos fixos e oraculo informado (a politica miope que conhece q), por distribuicao progressiva
(pmsp/lo_exact.py). Grava results/entrada292c_lo_exact.csv. Uso: python -m analysis.lo_exact_entrada292c
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pmsp import lo_exact as E  # noqa: E402

QHET = (0.3, 1.0, 3.0)
N, C = 1600, 0.40


def main():
    T = int(round(C * N * N))
    acc = dict(rand=0.0, fixed0=0.0, fixed1=0.0, dyn_informed=0.0)
    for q in QHET:
        P = E.tables(N, [1, 2], q1=q)[0]
        acc["rand"] += E.value(N, E.forward(N, T, P, E.pol_random(2, N))) / len(QHET)
        acc["fixed0"] += E.value(N, E.forward(N, T, P, E.pol_fixed(2, N, 0))) / len(QHET)
        acc["fixed1"] += E.value(N, E.forward(N, T, P, E.pol_fixed(2, N, 1))) / len(QHET)
        acc["dyn_informed"] += E.value(N, E.forward(N, T, P, E.pol_dynamic(2, N, P))) / len(QHET)
        print("q", q, {k: round(v, 3) for k, v in acc.items()}, flush=True)
    row = dict(cell="X1600", n=N, T=T, c=C, **{k: float(v) for k, v in acc.items()})
    with open(ROOT / "results" / "entrada292c_lo_exact.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(row.keys()))
        w.writeheader()
        w.writerow(row)
    print("escrito", row)


if __name__ == "__main__":
    main()
