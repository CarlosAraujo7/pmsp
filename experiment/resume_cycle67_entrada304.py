"""Resumable launcher for the Entry 304 battery (NOT part of the frozen preregistration).

It calls the frozen ``task`` of ``experiment.run_cycle67_lo_spread_entrada304`` unchanged,
skips cells whose JSON already exists, and runs the smaller horizons first.
Each cell is deterministic (fixed seeds), so the order and the restarts do not change any
result.  Written on 2026-12-21 after the first launch was stopped at Carlos's request
(machine lagging) before any cell finished; limited to 2 workers by his instruction.

Usage: python -m experiment.resume_cycle67_entrada304 [--workers 2]
"""
import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from experiment.run_cycle67_lo_spread_entrada304 import R, SPREADS, TS_, low_priority, tag, task  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    jobs = [(T, s) for T in sorted(TS_) for s in SPREADS
            if not (R / f"entrada304_cell_{tag(T, s)}.json").exists()]
    print(f"{len(jobs)} cells to run: {jobs}", flush=True)
    if jobs:
        # maxtasksperchild=1 frees each worker's memory after every cell
        with Pool(min(a.workers, len(jobs)), initializer=low_priority, maxtasksperchild=1) as pool:
            for r in pool.imap_unordered(task, jobs):
                print(f"{r} done", flush=True)
    print("ENTRY 304 COMPLETE", flush=True)


if __name__ == "__main__":
    main()
