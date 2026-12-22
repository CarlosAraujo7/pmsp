"""
analysis/kg_n400_diagnosis_entrada306c.py (Entrada 306c, POST HOC: camada B3 do plano da quinta revisao cega)
==========================================================================================================
Por que o KG com o modelo verdadeiro nao captura nada da camada do historico em n = 400 (X400: KG 90.46 contra (t, i) 90.59 e B* 91.18; captura -0.22), se captura 0.63-1.0 em n <= 200?
Decomposicao por valor oculto: o mesmo aprendiz (prior de tres atomos, modelo verdadeiro) com a verdade fixada em cada q (as mesmas sementes de teste 5.000.000+, 4.000 execucoes por q), contra o valor
EXATO, sob o mesmo q, da politica (t, i) guardada (Entrada 300) e do oraculo (miope sob q). Tambem o numero de tentativas do RLS_2 e, para comparar, as mesmas grandezas em XN200 e X40.
Hipotese (formulada antes de rodar este script): com T = 64.000 o fator H = T - t - 1 do KG online e' enorme e o KG explora o RLS_2 por tempo demais quando q = 0,3 (o valor da informacao e' medido
pela melhora da decisao no nivel ATUAL repetida em todo o horizonte, mas o nivel muda), entao a perda deve se concentrar em q = 0,3.
Uso: python -m analysis.kg_n400_diagnosis_entrada306c  -> results/entrada306c_kg_by_q.csv
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results"
CELLS = {"X40": (100, 4000), "XN200": (200, 16000), "X400": (400, 64000)}
QV = np.array([0.3, 1.0, 3.0])
QP = np.full(3, 1 / 3)
NREP, SEED_TEST = 4000, 5_000_000


def main():
    from pmsp import lo_misspec as MS
    from pmsp import lo_ti as TI
    rows = []
    for cell, (n, T) in CELLS.items():
        P1q, P2q = MS.truth_tables(n, "mult", tuple(QV))
        P1 = np.ascontiguousarray(P1q[0])
        pib = np.load(R / f"entrada300_ti_policy_{cell}.npy")
        bt = TI.block_of(T, pib.shape[0])
        for z, q in enumerate(QV):
            onehot = np.zeros(3); onehot[z] = 1.0
            # the learner keeps the uniform three-atom prior; only the truth is fixed at q
            fin, a1 = MS.sim_learner_gen(n, T, P1q, P2q, onehot, P1, np.ascontiguousarray(P2q[1]), QV.copy(), np.log(QP), 0, NREP, SEED_TEST)
            ti_q = TI.value_only(n, T, [(P1q[z], P2q[z])], [1.0], pib, bt)
            orc = MS.oracle_value(n, T, P1q[z:z + 1], P2q[z:z + 1], np.array([1.0]))
            rows.append(dict(cell=cell, n=n, T=T, q=float(q), kg=float(fin.mean()), kg_hw90=float(1.645 * fin.std(ddof=1) / np.sqrt(NREP)), ti=float(ti_q), oracle=float(orc),
                             kg_minus_ti=float(fin.mean() - ti_q), oracle_minus_ti=float(orc - ti_q), kg_rls2_trials=float(a1.mean())))
    D = pd.DataFrame(rows)
    D.to_csv(R / "entrada306c_kg_by_q.csv", index=False)
    pd.set_option("display.width", 200)
    print(D.round(3).to_string(index=False))
    print("\nmean over q (equal weights):")
    print(D.groupby("cell")[["kg", "ti", "oracle", "kg_minus_ti"]].mean().round(3))


if __name__ == "__main__":
    main()
