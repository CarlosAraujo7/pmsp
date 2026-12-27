"""experiment/run_c_threshold_entrada329.py (Entrada 329): regra de limiar 1/n (TR) e Thompson nas celulas da Entrada 324, com as mesmas sementes. 1 processo, retomavel."""
import csv
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiment.run_b_block_entrada324 import CELLS, Q, SEED, W  # noqa: E402
from pmsp import lo_block as BK  # noqa: E402
from pmsp import lo_ladder as LL  # noqa: E402
from pmsp import lo_threshold as TH  # noqa: E402

OUT = ROOT / "results" / "entrada329_threshold.csv"
COLS = ["cell", "n", "T", "arm", "nrep", "mean", "hw", "O", "loss_levels", "loss_hw", "rls2_q03", "seconds"]


if __name__ == "__main__":
    from analysis.lo_oracle_value import oracle  # noqa: E402
    done = {(r["cell"], r["arm"]) for r in csv.DictReader(OUT.open())} if OUT.exists() else set()
    with OUT.open("a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS)
        if not done:
            w.writeheader()
        for cell, n, T, N in CELLS:
            P1, P2 = LL.arrays(n, (1.0,))
            P1, P2 = P1[0].copy(), P2[0].copy()
            q = BK.sim_grg(n, 0, P1, P2, Q, W, 1, N, SEED)[2]
            for mode, arm in ((0, "tr"), (1, "thompson")):
                if (cell, arm) in done:
                    continue
                t0 = time.time()
                x, a = TH.sim(mode, n, T, P1, P2, Q, W, N, SEED)
                m, hw = BK.strat(x, q, Q, W)
                o = oracle(cell)
                w.writerow(dict(zip(COLS, [cell, n, T, arm, N, m, hw, o, (o - m) * n / 100, hw * n / 100, a[q == 0.3].mean(), time.time() - t0])))
                fh.flush()
                print(cell, arm, f"{m:.3f} +- {hw:.3f} loss {(o - m) * n / 100:.2f} {time.time() - t0:.0f}s", flush=True)
