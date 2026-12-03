"""
experiment/run_cycle61_de_probe_entrada297.py (Entrada 297, Ciclo 61)
=====================================================================
Fase 3: SONDA E COMPROMISSO no DE/BBOB com o ROTULO DA FUNCAO OCULTO (pmsp/de_probe.py). Mesmo desenho das Entradas 289-294: 24 funcoes BBOB, D = 10, NP = 100, T = 1000, instancias 1-5 para o ajuste e 6-15 para o teste,
3 sementes por instancia. Para cada (funcao, instancia, semente) roda a sonda ate' o maior K, e em cada K bifurca o estado e roda as cinco continuacoes ate' T (avaliacao pareada: ver pmsp/de_probe.py).
Dois tipos de sonda: `mix` (estrategia aleatoria balanceada em blocos de cinco: explora) e `fixed` (so' a estrategia agrupada de referencia FIXED_ARM = 0, DE/rand/1/bin, a melhor estrategia unica no pool das 24 funcoes
nos dados de ajuste da Entrada 289, escolhida ANTES de qualquer dado desta bateria: nao explora).
Estagios (cada um so' gera dados; reiniciavel: as tarefas ja' gravadas sao puladas):
  tune   instancias 1-5      -> results/de_probe_tune_entrada297.csv
  test   instancias 6-15     -> results/de_probe_test_entrada297.csv
Uso: python -m experiment.run_cycle61_de_probe_entrada297 --stage tune|test [--workers 4] [--probes mix,fixed] [--Ks 50,100,200]
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pmsp import de_probe as PR  # noqa: E402

R = ROOT / "results"
FUNS = list(range(1, 25))
TUNE_INST, TEST_INST = [1, 2, 3, 4, 5], list(range(6, 16))
N_SEED = 3
SEED0 = 97_000_000
FIXED_ARM = 0
FIELDS = ["fun", "inst", "seed_i", "probe", "K", "s0", "s1", "s2", "s3", "s4", "s", "ldiv", "lspr", "imp", "stag", "lg0", "lg1", "lg2", "lg3", "lg4"]
STAGE_INST = {"tune": TUNE_INST, "test": TEST_INST}


def low_priority():
    try:
        import psutil
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except Exception:
        pass


def seed_of(stage, fun, inst, si):
    """Semente da execucao: distinta por estagio, funcao, instancia e repeticao (a sonda e as cinco continuacoes compartilham o fluxo ate' a bifurcacao)."""
    return SEED0 + (0 if stage == "tune" else 500_000) + 1000 * fun + 10 * inst + si


def run_job(args, T=PR.T, NP=PR.NP, D=PR.D, problem=None):
    """Uma tarefa = (estagio, funcao, instancia, repeticao, tipo de sonda, Ks): devolve uma linha por K."""
    stage, fun, inst, si, probe, Ks = args
    rows = PR.probe_and_fork(fun, inst, seed_of(stage, fun, inst, si), tuple(Ks), T=T, probe=probe, arm=FIXED_ARM, problem=problem, NP=NP, D=D)
    out = []
    for r in rows:
        d = {k: float("nan") for k in FIELDS}
        d.update(fun=fun, inst=inst, seed_i=si, probe=probe)
        d.update(r)
        out.append(d)
    return out


def all_jobs(stage, probes, Ks):
    return [(stage, fu, ins, si, pr, tuple(Ks)) for fu in FUNS for ins in STAGE_INST[stage] for si in range(N_SEED) for pr in probes]


def pending(jobs, done):
    """Tarefas ainda nao gravadas (chave: funcao, instancia, repeticao, sonda)."""
    return [j for j in jobs if (j[1], j[2], j[3], j[4]) not in done]


def load_done(path):
    if not Path(path).exists():
        return set()
    done = set()
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            done.add((int(r["fun"]), int(r["inst"]), int(r["seed_i"]), r["probe"]))
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["tune", "test"], required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--probes", default="mix,fixed")
    ap.add_argument("--Ks", default="50,100,200")
    a = ap.parse_args()
    low_priority()
    out = R / f"de_probe_{a.stage}_entrada297.csv"
    probes, Ks = a.probes.split(","), [int(k) for k in a.Ks.split(",")]
    done = load_done(out)
    jobs = pending(all_jobs(a.stage, probes, Ks), done)
    new_file = not out.exists()
    t0 = time.time()
    print(f"{a.stage}: {len(jobs)} tarefas pendentes ({len(done)} ja' gravadas)", flush=True)
    with open(out, "a", newline="", encoding="utf-8") as f, Pool(a.workers, initializer=low_priority) as pool:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            w.writeheader()
        for i, rows in enumerate(pool.imap_unordered(run_job, jobs, chunksize=1)):
            w.writerows(rows)
            f.flush()
            if (i + 1) % 30 == 0:
                print(f"{i + 1}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
    print("done", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
