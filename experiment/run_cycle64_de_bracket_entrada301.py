"""
experiment/run_cycle64_de_bracket_entrada301.py (Entrada 301, Ciclo 64: potencial de dois lados no DE)
====================================================================================================
Bateria REGISTRADA (previsoes e hashes em results/entrada301_predictions.csv e results/entrada301_prereg_hashes.txt ANTES de rodar). Para cada uma das 24 funcoes BBOB (D = 10), instancias 1-5 (ajuste) e 6-15
(teste), 3 sementes: as 25 politicas de dois segmentos (A ate' s = 500, B depois) na mesma execucao, com as caracteristicas de estado em s (pmsp/de_bracket.py). Retomavel: cada linha e' gravada ao terminar.
Saida: results/entrada301_bracket.csv. Prioridade abaixo do normal.
Uso: python -m experiment.run_cycle64_de_bracket_entrada301 [--workers 4]
"""
from __future__ import annotations

import argparse
import csv
import sys
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
R = ROOT / "results"
OUT = R / "entrada301_bracket.csv"
FUNS = list(range(1, 25))
STAGE_INST = {"tune": [1, 2, 3, 4, 5], "test": list(range(6, 16))}
N_SEED = 3
SEED0 = 302_000_000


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
    from pmsp import de_bracket as BR
    row = BR.bracket_run(fun, inst, seed_of(stage, fun, inst, si))
    row.update(stage=stage, seed_i=si)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    done = set()
    if OUT.exists():
        with open(OUT, newline="") as fh:
            for r in csv.DictReader(fh):
                done.add((r["stage"], int(r["fun"]), int(r["inst"]), int(r["seed_i"])))
    tasks = [(st, fu, ins, si) for st in ("tune", "test") for fu in FUNS for ins in STAGE_INST[st] for si in range(N_SEED) if (st, fu, ins, si) not in done]
    print(f"{len(tasks)} runs to do ({len(done)} done)", flush=True)
    writer, fh = None, None
    with Pool(a.workers, initializer=low_priority) as pool:
        for k, row in enumerate(pool.imap_unordered(task, tasks), 1):
            if writer is None:
                new = not OUT.exists()
                fh = open(OUT, "a", newline="")
                writer = csv.DictWriter(fh, fieldnames=list(row.keys()))
                if new:
                    writer.writeheader()
            writer.writerow(row)
            fh.flush()
            if k % 50 == 0:
                print(f"  {k}/{len(tasks)}", flush=True)
    if fh:
        fh.close()
    print("BRACKET RUNS COMPLETE", flush=True)


if __name__ == "__main__":
    main()
