"""
experiment/run_c3_de20_entrada313.py (Entrada 313, camada C3 do plano da sexta revisao cega)
==========================================================================================
24 funcoes BBOB em D = 20, instancias 1-5 (afinacao) e 6-15 (teste), 2 sementes por instancia: as 125 politicas de tres segmentos
(pmsp/de_bracket3.py, T = 600, cortes 200/400) na mesma execucao. Retomavel (cada linha gravada ao terminar) em
results/entrada313_bracket3.csv. No maximo 2 workers, prioridade BelowNormal.
"""
from __future__ import annotations

import csv
import sys
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
R = ROOT / "results"
OUT = R / "entrada313_bracket3.csv"
FUNS = list(range(1, 25))
STAGE_INST = {"tune": [1, 2, 3, 4, 5], "test": list(range(6, 16))}
N_SEED = 2
SEED0 = 313_000_000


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
    from pmsp import de_bracket3 as B3
    row = B3.bracket3_run(fun, inst, seed_of(stage, fun, inst, si))
    row.update(stage=stage, seed_i=si)
    return row


def main():
    done = set()
    if OUT.exists():
        with OUT.open() as fh:
            for r in csv.DictReader(fh):
                done.add((r["stage"], int(r["fun"]), int(r["inst"]), int(r["seed_i"])))
    jobs = [(st, fu, ins, si) for fu in FUNS for st, insts in STAGE_INST.items() for ins in insts for si in range(N_SEED)]
    jobs = [j for j in jobs if j not in done]
    jobs.sort(key=lambda j: -(j[1] in (21, 22)))   # as funcoes caras primeiro
    print(f"{len(jobs)} runs to do ({len(done)} done)", flush=True)
    writer = None
    with Pool(2, initializer=low_priority) as pool, OUT.open("a", newline="") as fh:
        for k, row in enumerate(pool.imap_unordered(task, jobs)):
            if writer is None:
                writer = csv.DictWriter(fh, fieldnames=list(row.keys()))
                if not done and k == 0:
                    writer.writeheader()
            writer.writerow(row)
            fh.flush()
            if k % 20 == 0:
                print(f"{k + 1}/{len(jobs)} f{row['fun']} {row['stage']} i{row['inst']}", flush=True)


if __name__ == "__main__":
    main()
