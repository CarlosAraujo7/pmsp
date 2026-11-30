"""
experiment/run_cycle57c_lo_entrada292c.py (Entrada 292c)
========================================================
Teste de CRUZAMENTO em n = 1600 (c = 0,40, qualidade oculta q em {0,3; 1; 3}, T = 1.024.000): o prêmio offline (cronograma validado menos o melhor aprendiz) caiu de 2,89 para 0,58 pontos entre
n = 100 e n = 800 (analise pareada pos hoc da Entrada 292b); aqui n dobra de novo. Reaproveita o executor congelado da Entrada 292 (R.Cell, sementes de teste iguais entre metodos: a qualidade oculta e o
nivel inicial de cada execucao sao os mesmos em todos os metodos, o que permite diferencas PAREADAS).
Ajuste pequeno (300 execucoes por ponto): cronograma com a troca em {0,6; 0,8; 1; 1,2; 1,4} x (51.200 x 4 = a troca escolhida em X800, escalada por n^2) e GRG com tau em {3.200; 4.800; 6.400; 9.600}
(a escolha de X800 era 3.200). Sem ajuste: AP padrao (beta 0,1), AP com beta 0,2 (o ajustado em X800), PM padrao, PG com lr 0,3 (o ajustado em X800). Teste: 2.000 execucoes por metodo.
Saidas: results/entrada292_lo_X1600_summary.csv (mesmas colunas das demais celulas), entrada292_lo_runs_X1600.npz.
Uso: python -m experiment.run_cycle57c_lo_entrada292c
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from analysis import lo_cells_entrada292b as B  # noqa: E402
from analysis.lo_cells_entrada292 import CELLS  # noqa: E402
from experiment import run_cycle57_lo_entrada292 as R  # noqa: E402

CELLS["X1600"] = dict(n=1600, c=0.40, ks=[1, 2], lazy=None, q=B.QHET, credit=0)
NTUNE, NTEST = 300, 2000


def main():
    R.low_priority()
    cell = R.Cell("X1600")
    n, T = cell.n, cell.T
    t0 = time.time()
    best_s = (-1e18, None)
    for f in (0.6, 0.8, 1.0, 1.2, 1.4):
        s = int(51200 * 4 * f)
        m = float(cell.run("sched", R.hpv(1, 0, s), NTUNE, R.SEED_TUNE)[0].mean())
        if m > best_s[0]:
            best_s = (m, s)
    best_t = (-1e18, None)
    for tau in (3200, 4800, 6400, 9600):
        m = float(cell.run("grg", R.hpv(tau), NTUNE, R.SEED_TUNE)[0].mean())
        if m > best_t[0]:
            best_t = (m, tau)
    print(f"[X1600] ajuste feito em {time.time() - t0:.0f}s: troca {best_s[1]}, tau {best_t[1]}", flush=True)
    methods = {"rand": ("rand", R.hpv()), "fixed0": ("fixed", R.hpv(0)), "sched_val": ("sched", R.hpv(1, 0, best_s[1])), "grg_tuned": ("grg", R.hpv(best_t[1])),
               "ap_def": ("ap", R.hpv(0.1, 0.3, 0.05)), "ap_tuned": ("ap", R.hpv(0.2, 0.3, 0.05)), "pm_def": ("pm", R.hpv(0.3, 0.05)), "pg_tuned": ("pg", R.hpv(0.3))}
    rows, runs = [], {}
    for m, (agent, hp) in methods.items():
        fin, succ, a1lo, nlo, a1hi, nhi = cell.run(agent, hp, NTEST, R.SEED_TEST)
        runs[m] = fin.astype(np.float32)
        rows.append(dict(cell="X1600", method=m, agent=agent, hp=json.dumps([round(float(x), 4) for x in hp[:4]]), mean=float(fin.mean()), sd=float(fin.std(ddof=1)),
                         se=float(fin.std(ddof=1) / np.sqrt(NTEST)), n=NTEST, succ=float(succ.mean()), share1_lo=float(a1lo.sum() / max(nlo.sum(), 1.0)),
                         share1_hi=float(a1hi.sum() / max(nhi.sum(), 1.0)), static_arm=0, credit=0, T=T, ntune=NTUNE))
        print(f"[X1600] {m} {rows[-1]['mean']:.2f} ({time.time() - t0:.0f}s)", flush=True)
    out = ROOT / "results"
    with open(out / "entrada292_lo_X1600_summary.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    np.savez_compressed(out / "entrada292_lo_runs_X1600.npz", **runs)
    print("[X1600] concluido", flush=True)


if __name__ == "__main__":
    main()
