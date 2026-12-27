"""
experiment/run_b_block_entrada324.py (Entrada 324, passo B da nona revisao): KG em bloco (BKG), em bloco ao longo da trajetoria (BTKG, M = 12), KG, Bayes-miope e GRG,
nas celulas principais e em c = 0.4 com n = 800 e 1600. Modelo e prior verdadeiros (o GRG nao usa modelo). Um processo, retomavel, sementes 950.000.000+.
Saida: results/entrada324_block.csv (uma linha por aprendiz e celula) e results/entrada324_runs_<cell>.npz (valores finais por execucao, para diferencas pareadas).
"""
import csv
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pmsp import lo_block as BK  # noqa: E402
from pmsp import lo_horizon as LH  # noqa: E402
from pmsp import lo_ladder as LL  # noqa: E402

R = ROOT / "results"
Q, W = np.array([0.3, 1.0, 3.0]), np.full(3, 1 / 3)
CELLS = [("X10", 100, 1000, 200000), ("X25", 100, 2500, 200000), ("X40", 100, 4000, 200000), ("XN200", 200, 16000, 100000),
         ("X400", 400, 64000, 60000), ("X800", 800, 256000, 24000), ("X1600", 1600, 1024000, 9000)]
SEED = 950_000_000
ARMS = ("myopic", "kg", "bkg", "btkg", "grg_2n", "grg_log")
OUT = R / "entrada324_block.csv"
COLS = ["cell", "n", "T", "arm", "nrep", "mean", "hw", "x_q03", "x_q1", "x_q3", "rls2_q03", "rls2_q1", "rls2_q3", "seconds"]


def simulate(arm, n, T, P1, P2, N):
    if arm in ("kg", "myopic"):
        return LH.sim_horizon(n, T, P1, P2, Q, W, P1, P2, Q, np.log(W), 0 if arm == "kg" else 2, N, SEED)
    if arm == "grg_2n":
        return BK.sim_grg(n, T, P1, P2, Q, W, 2 * n, N, SEED)[:2]
    if arm == "grg_log":
        return BK.sim_grg(n, T, P1, P2, Q, W, int(0.4 * n * np.log(n)), N, SEED)[:2]
    return BK.sim_block(0 if arm == "bkg" else 1, n, T, P1, P2, Q, W, 12, N, SEED)[:2]


if __name__ == "__main__":
    done = {(r["cell"], r["arm"]) for r in csv.DictReader(OUT.open())} if OUT.exists() else set()
    with OUT.open("a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS)
        if not done:
            w.writeheader()
        for cell, n, T, N in CELLS:
            P1, P2 = LL.arrays(n, (1.0,))
            P1, P2 = P1[0].copy(), P2[0].copy()
            q = BK.sim_grg(n, 0, P1, P2, Q, W, 1, N, SEED)[2]
            f = R / f"entrada324_runs_{cell}.npz"
            keep = dict(np.load(f)) if f.exists() else {}
            keep["q"] = q.astype(np.float32)
            for arm in ARMS:
                if (cell, arm) in done:
                    continue
                t0 = time.time()
                x, a = simulate(arm, n, T, P1, P2, N)
                m, hw = BK.strat(x, q, Q, W)
                keep[arm] = x.astype(np.float32)
                np.savez_compressed(f, **keep)
                w.writerow(dict(zip(COLS, [cell, n, T, arm, N, m, hw] + [x[q == z].mean() for z in Q] + [a[q == z].mean() / T for z in Q] + [time.time() - t0])))
                fh.flush()
                print(cell, arm, f"{m:.3f} +- {hw:.3f} {time.time() - t0:.0f}s", flush=True)
