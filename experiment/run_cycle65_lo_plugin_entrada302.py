"""
experiment/run_cycle65_lo_plugin_entrada302.py (Entrada 302, Ciclo 65)
====================================================================
A politica offline (t, i) AFINADA POR DADOS (pmsp/lo_plugin.py) nas cinco celulas da Entrada 300, com as MESMAS execucoes de afinacao do aprendiz `ratio_ts` (sementes 300.000.000+, 500 execucoes; 200 em X400).
Por celula: estimacao (tabelas e q por execucao), prior empirica de 5 atomos, subida de gradiente da (t, i) em 50 blocos sob o modelo estimado (dois pontos iniciais), avaliacao EXATA sob o modelo verdadeiro.
Saida: results/entrada302_plugin_{cell}.json e entrada302_policy_{cell}.npy. Prioridade abaixo do normal.
Uso: python -m experiment.run_cycle65_lo_plugin_entrada302 [--workers 4]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
R = ROOT / "results"
CELLS = {"X10": (100, 1000), "X25": (100, 2500), "X40": (100, 4000), "XN200": (200, 16000), "X400": (400, 64000)}
N_TUNE = {"X10": 500, "X25": 500, "X40": 500, "XN200": 500, "X400": 200}
QV = np.array([0.3, 1.0, 3.0])
QP = np.full(3, 1 / 3)
NBLOCKS, ITERS, SEED_TUNE, K = 50, 300, 300_000_000, 5


def low_priority():
    try:
        import psutil
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except Exception:
        pass


def task(cell):
    low_priority()
    from experiment.run_cycle63_lo_info_entrada300 import exact_row, host_tables
    from pmsp import lo_plugin as PL
    from pmsp import lo_ti as TI
    n, T = CELLS[cell]
    P1, P2 = host_tables(n)
    a2, s2, a1, s1 = PL.sim_explore_runs(n, T, P1, P2, QV, QP, N_TUNE[cell], SEED_TUNE)
    P1m, f, qhat = PL.estimate(a2, s2, a1, s1)
    qa, w = PL.atoms(qhat, K)
    tabs_hat = PL.plugin_tabs(P1m, f, qa)
    tabs_true = TI.tables_q(n, QV)
    bt = TI.block_of(T, NBLOCKS)
    r = exact_row(cell)
    P2m = sum(wq * P2q for (_, P2q), wq in zip(tabs_hat, w))
    starts = {"schedule": TI.start_schedule(n, NBLOCKS, T, float(int(r.sched_a1)), float(int(r.sched_a2)), int(r.sched_s)),
              "plugin_myopic": np.repeat((P2m > P1m).astype(float)[None, :], NBLOCKS, axis=0)}
    out = dict(cell=cell, n=n, T=T, tune_runs=N_TUNE[cell], atoms=[float(x) for x in qa], weights=[float(x) for x in w])
    best = None
    t0 = time.time()
    for name, p0 in starts.items():
        Jhat, pib, hist = TI.ascend(n, T, tabs_hat, w, p0, NBLOCKS, iters=ITERS)
        Jtrue = TI.value_only(n, T, tabs_true, QP, pib, bt)
        out[f"plugin_{name}_hat"] = float(Jhat)
        out[f"plugin_{name}_true"] = float(Jtrue)
        out[f"plugin_{name}_iters"] = len(hist) - 1
        if best is None or Jhat > best[0]:                     # the choice between starts uses the ESTIMATED model only
            best = (Jhat, Jtrue, pib, name)
    out.update(plugin_hat=float(best[0]), plugin_true=float(best[1]), plugin_from=best[3], seconds=time.time() - t0)
    np.save(R / f"entrada302_policy_{cell}.npy", best[2])
    (R / f"entrada302_plugin_{cell}.json").write_text(json.dumps(out, indent=1))
    return cell


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    order = sorted(CELLS, key=lambda c: -CELLS[c][0] * CELLS[c][1])
    with Pool(min(a.workers, len(order)), initializer=low_priority) as pool:
        for c in pool.imap_unordered(task, order):
            print(f"{c} done", flush=True)
    print("PLUGIN COMPLETE", flush=True)


if __name__ == "__main__":
    main()
