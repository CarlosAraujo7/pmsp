"""Exploratory pilot (NOT registered), 2026-12-03: the exact Bayes-optimal value (pmsp/lo_bamdp.py) of the hidden-quality cells.
Usage: python analysis/pilots_20261203/pilot_bamdp_cells.py CELL [G]    CELL in X10 X25 X40 X60 XN200 X400"""
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from pmsp import lo_bamdp as BA  # noqa: E402

CELLS = {"X10": (100, 1000), "X25": (100, 2500), "X40": (100, 4000), "X60": (100, 6000), "XN200": (200, 16000), "X400": (400, 64000)}
if __name__ == "__main__":
    try:
        import psutil
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except Exception:
        pass
    cell = sys.argv[1]
    G = int(sys.argv[2]) if len(sys.argv) > 2 else 30
    n, T = CELLS[cell]
    t0 = time.time()
    v = BA.bayes_optimal_value(n, T, [0.3, 1.0, 3.0], [1 / 3, 1 / 3, 1 / 3], G=G)
    print(f"{cell}: n={n} T={T} G={G}  B* = {v:.3f}  ({time.time() - t0:.0f}s)", flush=True)
