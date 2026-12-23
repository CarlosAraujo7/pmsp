"""
experiment/run_c1_ctx20_entrada316.py (Entrada 316, camada C1 da setima revisao cega)
==================================================================================
Os 7 seletores do hospedeiro com credito alinhado (log_incumbent, limite superior com f_opt; rel_incumbent, praticavel) e os
aprendizes que conhecem o tempo (pmsp/de_ctx20: seg_eps, seg_ucb) com os tres creditos, no regime da Entrada 313 (D = 20,
NP = 100, T = 600), nas MESMAS execucoes de afinacao e teste (mesmas sementes). Retomavel em results/entrada316_ctx20.csv.
No maximo 2 workers, prioridade BelowNormal.
"""
from __future__ import annotations

import csv
import sys
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
R = ROOT / "results"
OUT = R / "entrada316_ctx20.csv"
HOST = ["ql_std", "ql_rt", "ucb", "pg", "pm", "ap", "etc"]
METHODS = [f"{m}|{c}" for c in ("log_incumbent", "rel_incumbent") for m in HOST] + [f"{m}|{c}" for m in ("seg_eps", "seg_ucb") for c in ("success", "log_incumbent", "rel_incumbent")]
FUNS = list(range(1, 25))
STAGE_INST = {"tune": [1, 2, 3, 4, 5], "test": list(range(6, 16))}
N_SEED = 2
SEED0 = 313_000_000   # as sementes da Entrada 313


def seed_of(stage, fun, inst, si):
    return SEED0 + (0 if stage == "tune" else 500_000) + 1000 * fun + 10 * inst + si


def low_priority():
    try:
        import psutil
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except Exception:
        pass


def task(args):
    stage, fun, inst, si = args
    from pmsp import de_ctx20 as CX
    row = dict(stage=stage, fun=fun, inst=inst, seed_i=si, seed=seed_of(stage, fun, inst, si))
    for mc in METHODS:
        m, c = mc.split("|")
        row[mc] = CX.run_ctx20(fun, inst, m, row["seed"], c, T=600, NP=100, D=20)["lg"]
    return row


def main():
    done = set()
    if OUT.exists():
        with OUT.open() as fh:
            for r in csv.DictReader(fh):
                done.add((r["stage"], int(r["fun"]), int(r["inst"]), int(r["seed_i"])))
    jobs = [(st, fu, ins, si) for fu in FUNS for st, insts in STAGE_INST.items() for ins in insts for si in range(N_SEED)]
    jobs = [j for j in jobs if j not in done]
    print(f"{len(jobs)} runs to do", flush=True)
    with Pool(2, initializer=low_priority) as pool, OUT.open("a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["stage", "fun", "inst", "seed_i", "seed"] + METHODS)
        if not done:
            w.writeheader()
        for k, row in enumerate(pool.imap_unordered(task, jobs)):
            w.writerow(row)
            fh.flush()
            if k % 40 == 0:
                print(f"{k + 1}/{len(jobs)}", flush=True)


if __name__ == "__main__":
    main()
