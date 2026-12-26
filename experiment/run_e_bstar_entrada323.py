"""
experiment/run_e_bstar_entrada323.py (Entrada 323, passo E da nona revisao): recalcula com pmsp/lo_bstar todo B* que usava a grade linear G = 30.
Um processo, prioridade baixa, retomavel (uma linha por tarefa em results/entrada323_bstar.csv), tarefas curtas primeiro.
  main    X10, X25, X40, XN200, X400 (Entradas 300/305/318/321), malhas 0.5 e 0.25 + politica simulada com crenca exata
  drift   lam = 2, 8 e n = 100, 200, 400 (Entradas 311/312), malhas 0.5 e 0.25 (n = 400: 0.5 e 1/3) + simulacao
  spread  12 celulas (Entradas 304/305); truth  both/shape/add em X25 e X40 (Entradas 307/308)
  em      B* no modelo EM das 22 celulas x N = 100, 500 (Entrada 309; o ajuste e' refeito com a mesma semente, S_em e' o guardado)
"""
import csv
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pmsp import lo_bstar as BS  # noqa: E402
from pmsp import lo_lab2 as L2  # noqa: E402
from pmsp import lo_misspec as MS  # noqa: E402
from experiment.run_r6b3_prerun_entrada309 import MAIN, SEED_TUNE, K_EM, NBINS, cells  # noqa: E402

OUT = ROOT / "results" / "entrada323_bstar.csv"
COLS = ["kind", "cell", "n", "T", "lam", "h", "value", "sim", "sim_hw", "nrep", "seconds"]
W = np.full(3, 1 / 3)
Q = (0.3, 1.0, 3.0)
NREP = {100: 200000, 200: 60000, 400: 30000}


def jobs():
    J = []
    for c, (n, T) in MAIN.items():
        J += [("main", c, n, T, 0.0, h) for h in (0.5, 0.25)]
    for n in (100, 200, 400):
        for lam in (2.0, 8.0):
            J += [("drift", f"n{n}_lam{lam:g}", n, int(round(0.4 * n * n)), lam, h) for h in ((0.5, 0.25) if n < 400 else (0.5, 1 / 3))]
    for c in cells():
        if not c["name"].startswith("mult_"):
            J += [("truth" if "s" not in c else "spread", c["name"], c["n"], c["T"], 0.0, h) for h in (0.5, 0.25)]
        J += [("em", f"{c['name']}_N{N}", c["n"], c["T"], 0.0, 0.25) for N in (100, 500)]
    cost = lambda j: j[2] * j[3] / j[5] ** 2 * (2 if j[0] == "drift" else 1)
    return sorted(J, key=cost)


def tables(kind, cell, n, T):
    if kind in ("main", "drift"):
        return (*MS.truth_tables(n, "mult", Q), W)
    c = {x["name"]: x for x in cells()}[cell.rsplit("_N", 1)[0] if kind == "em" else cell]
    P1, P2 = MS.truth_tables(n, c["truth"], tuple(c["qv"]))
    if kind != "em":
        return P1, P2, W
    a1, s1, a2, s2 = L2.sim_explore_runs_full(n, T, P1, P2, W, int(cell.rsplit("_N", 1)[1]), SEED_TUNE)
    fit = L2.em_fit(a1, s1, a2, s2, n, K=K_EM, nbins=NBINS)
    o = np.argsort(fit["M2"][:, :n].mean(axis=1) - fit["M1"][:, :n].mean(axis=1))          # atomos em ordem crescente da vantagem do RLS_2
    return fit["M1"][o], fit["M2"][o], fit["w"][o]


if __name__ == "__main__":
    done = set()
    if OUT.exists():
        done = {(r["kind"], r["cell"], round(float(r["h"]), 4)) for r in csv.DictReader(OUT.open())}
    with OUT.open("a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS)
        if not done:
            w.writeheader()
        for kind, cell, n, T, lam, h in jobs():
            if (kind, cell, round(h, 4)) in done:
                continue
            t0 = time.time()
            P1, P2, prior = tables(kind, cell, n, T)
            sim = kind in ("main", "drift") and h == 0.5
            v, pol = BS.solve(n, T, P1, P2, prior, h_switch=lam / T, h=h, nslices=100 if sim else 0)
            m, hw = BS.simulate(n, T, P1, P2, prior, pol, NREP[n], 910_000_000, h_switch=lam / T) if sim else (np.nan, np.nan)
            w.writerow(dict(kind=kind, cell=cell, n=n, T=T, lam=lam, h=h, value=v, sim=m, sim_hw=hw, nrep=NREP[n] if sim else 0, seconds=time.time() - t0))
            fh.flush()
            print(kind, cell, f"h={h:.3f} {v:.4f} sim {m:.4f} +- {hw:.4f} {time.time() - t0:.0f}s", flush=True)
