"""
experiment/run_cycle62_de_fresh_entrada298.py (Entrada 298, Ciclo 61b)
=====================================================================
CONFIRMACAO da sonda e compromisso (Entrada 297) em instancias NOVAS do BBOB: 16 a 25, nunca usadas em nenhuma entrada (as instancias de ajuste foram 1-5 e as de teste das Entradas 289-297, 6-15; o pacote `cma`
instancia qualquer numero de instancia com deslocamentos e rotacoes proprios). Os modelos de classe sao os ajustados na Entrada 297 (instancias de ajuste 1-5), sem reajuste. Mesmo hospedeiro (D = 10, NP = 100, T = 1000,
cinco estrategias), 24 funcoes, 3 sementes por instancia, sementes novas (SEED0 = 98.000.000).
Estagios (so' geram dados; reiniciaveis: as tarefas ja' gravadas sao puladas):
  probe     a sonda `mix` em K = 200 (a escolha da Entrada 297) e a sonda `fixed` (so' a estrategia agrupada arm0) no K escolhido para ela SO' nos dados de ajuste da Entrada 297 (results/entrada298_selected.json, gravado
            ANTES de qualquer execucao desta bateria): uma bifurcacao com as cinco continuacoes por execucao        -> results/de_probe_fresh_entrada298.csv
  controls  o controle aleatorio por geracao (`rand`) e as cinco estrategias fixas (arm0..arm4) nas mesmas instancias novas  -> results/de_controls_fresh_entrada298.csv
Uso: python -m experiment.run_cycle62_de_fresh_entrada298 --stage probe|controls [--workers 4]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pmsp import de_host as DH  # noqa: E402
from pmsp import de_probe as PR  # noqa: E402

R = ROOT / "results"
FUNS = list(range(1, 25))
FRESH_INST = list(range(16, 26))
N_SEED = 3
SEED0 = 98_000_000
FIXED_ARM = 0
PROBE_FIELDS = ["fun", "inst", "seed_i", "probe", "K", "s0", "s1", "s2", "s3", "s4", "s", "ldiv", "lspr", "imp", "stag", "lg0", "lg1", "lg2", "lg3", "lg4"]
CONTROL_FIELDS = ["fun", "inst", "seed_i", "method", "err", "lg"]
METHODS = ["rand", "arm0", "arm1", "arm2", "arm3", "arm4"]


def low_priority():
    try:
        import psutil
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except Exception:
        pass


def seed_of(kind, fun, inst, si):
    """Semente distinta por tipo de tarefa, funcao, instancia (16-25) e repeticao."""
    return SEED0 + (0 if kind == "probe" else 500_000) + 1000 * fun + 10 * (inst - 15) + si


def selected():
    return json.loads((R / "entrada298_selected.json").read_text(encoding="utf-8"))


def run_probe_job(args, T=PR.T, NP=PR.NP, D=PR.D, problem=None):
    fun, inst, si, probe, K = args
    rows = PR.probe_and_fork(fun, inst, seed_of("probe", fun, inst, si), (K,), T=T, probe=probe, arm=FIXED_ARM, problem=problem, NP=NP, D=D)
    out = []
    for r in rows:
        d = {k: float("nan") for k in PROBE_FIELDS}
        d.update(fun=fun, inst=inst, seed_i=si, probe=probe)
        d.update(r)
        out.append(d)
    return out


def run_control_job(args, runner=None):
    fun, inst, si, method = args
    r = (runner or DH.run_de)(fun, inst, method, seed_of("controls", fun, inst, si))
    return [dict(fun=fun, inst=inst, seed_i=si, method=method, err=r["err"], lg=r["lg"])]


def probe_jobs(sel):
    return [(fu, ins, si, pr, int(sel[pr]["K"])) for fu in FUNS for ins in FRESH_INST for si in range(N_SEED) for pr in ("mix", "fixed")]


def control_jobs():
    return [(fu, ins, si, m) for fu in FUNS for ins in FRESH_INST for si in range(N_SEED) for m in METHODS]


def load_done(path, keycol):
    if not Path(path).exists():
        return set()
    with open(path, newline="", encoding="utf-8") as f:
        return {(int(r["fun"]), int(r["inst"]), int(r["seed_i"]), r[keycol]) for r in csv.DictReader(f)}


def pending(jobs, done):
    return [j for j in jobs if (j[0], j[1], j[2], j[3]) not in done]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["probe", "controls"], required=True)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    low_priority()
    if a.stage == "probe":
        out, fields, fn, keycol = R / "de_probe_fresh_entrada298.csv", PROBE_FIELDS, run_probe_job, "probe"
        jobs = pending(probe_jobs(selected()), load_done(out, keycol))
    else:
        out, fields, fn, keycol = R / "de_controls_fresh_entrada298.csv", CONTROL_FIELDS, run_control_job, "method"
        jobs = pending(control_jobs(), load_done(out, keycol))
    new_file = not out.exists()
    t0 = time.time()
    print(f"{a.stage}: {len(jobs)} tarefas pendentes", flush=True)
    with open(out, "a", newline="", encoding="utf-8") as f, Pool(a.workers, initializer=low_priority) as pool:
        w = csv.DictWriter(f, fieldnames=fields)
        if new_file:
            w.writeheader()
        for i, rows in enumerate(pool.imap_unordered(fn, jobs, chunksize=1)):
            w.writerows(rows)
            f.flush()
            if (i + 1) % 60 == 0:
                print(f"{i + 1}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
    print("done", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
