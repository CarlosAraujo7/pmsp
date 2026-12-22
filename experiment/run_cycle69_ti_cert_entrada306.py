"""
experiment/run_cycle69_ti_cert_entrada306.py (Entrada 306, Ciclo 69: certificacao do degrau (t, i))
==================================================================================================
Camada B1 do plano da quinta revisao cega (revisao_cega_cec_2026-12-21.md). Duas baterias, no maximo 2 workers, prioridade abaixo do normal:

tiny  : celulas minusculas (n in {6, 8, 10}, T = c n^2 com c in {0.4, 1.0}, nblocks in {1, 2}; prior {0.3, 1, 3} uniforme). Referencia = max(melhor vertice, melhor de 4096 politicas aleatorias, as subidas do laboratorio,
        subida de gradiente a partir do melhor vertice e de 20 pontos iniciais aleatorios). Comparada com a melhor subida a partir dos pontos iniciais do laboratorio (miope da media das classes,
        so' RLS_1, so' RLS_2).                                                   -> results/entrada306_tiny.csv
main  : celulas do laboratorio. n = 100 (X10, X25, X40): pontos iniciais novos (constante 0,5; aleatorios com sementes 1 e 2) e a continuacao da politica guardada, 600 iteracoes cada;
        XN200 (600 iteracoes) e X400 (300 iteracoes): so' a continuacao da politica guardada (custo).   -> results/entrada306_main_{cell}.json
Pula o que ja existe. Uso: python -m experiment.run_cycle69_ti_cert_entrada306 [--workers 2] [--only tiny|main]
"""
from __future__ import annotations

import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results"
QV, QP = (0.3, 1.0, 3.0), (1 / 3, 1 / 3, 1 / 3)
NBLOCKS_MAIN = 50
CELLS = {"X10": (100, 1000), "X25": (100, 2500), "X40": (100, 4000), "XN200": (200, 16000), "X400": (400, 64000)}
TINY = [(n, c, nb) for n in (6, 8, 10) for c in (0.4, 1.0) for nb in (1, 2)]
N_RANDOM_STARTS, N_SAMPLES = 20, 4096


def low_priority():
    try:
        import psutil
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except Exception:
        pass


def tiny_task(_):
    low_priority()
    import pandas as pd
    from pmsp import lo_ti as TI
    from pmsp import lo_ti_cert as C
    rows = []
    for n, c, nb in TINY:
        T = max(2, int(round(c * n * n)))
        tabs = TI.tables_q(n, QV)
        t0 = time.time()
        Jv, piv = C.enumerate_vertices(n, T, QV, QP, nb)
        Js = C.sample_random(n, T, QV, QP, nb, N_SAMPLES, seed=1000 + n * 10 + nb)
        Jfv, _, _ = TI.ascend(n, T, tabs, QP, piv, nb, iters=300)
        rng = np.random.default_rng(2000 + n * 10 + nb)
        Jr = []
        for _k in range(N_RANDOM_STARTS):
            p0 = np.zeros((nb, n + 1)); p0[:, :n] = rng.random((nb, n))
            Jr.append(float(TI.ascend(n, T, tabs, QP, p0, nb, iters=300)[0]))
        lab = C.ascend_like_lo_ti(n, T, QV, QP, nb, iters=300)
        ref = max(Jv, Js, float(Jfv), max(Jr), max(lab.values()))
        rows.append(dict(n=n, c=c, T=T, nblocks=nb, vertex=Jv, sample=Js, from_vertex=float(Jfv), random_starts_best=max(Jr), reference=ref,
                         lab_class_myopic=lab["class_myopic"], lab_all_rls1=lab["all_rls1"], lab_all_rls2=lab["all_rls2"], lab_best=max(lab.values()),
                         gap=ref - max(lab.values()), seconds=time.time() - t0))
    pd.DataFrame(rows).to_csv(R / "entrada306_tiny.csv", index=False)
    return "tiny"


def main_task(cell):
    low_priority()
    from pmsp import lo_ti as TI
    n, T = CELLS[cell]
    E = json.loads((R / f"entrada300_exact_{cell}.json").read_text())
    stored = np.load(R / f"entrada300_ti_policy_{cell}.npy")
    tabs = TI.tables_q(n, QV)
    logf = open(R / "_scratch_probe" / f"entrada306_main_{cell}.log", "w")

    def log(s):
        logf.write(s + "\n"); logf.flush()
    starts = {"continue_stored": stored}
    if n == 100:
        starts["const_half"] = np.full((NBLOCKS_MAIN, n + 1), 0.5)
        for sd in (1, 2):
            starts[f"random_{sd}"] = np.random.default_rng(sd).random((NBLOCKS_MAIN, n + 1))
    iters = 300 if cell == "X400" else 600
    out = dict(cell=cell, n=n, T=T, ti_stored=float(E["ti"]), bstar=float(E["bstar"]), iters=iters)
    for name, p0 in starts.items():
        t0 = time.time()
        log(f"{cell}: start {name}")
        J, pib, hist = TI.ascend(n, T, tabs, QP, p0, NBLOCKS_MAIN, iters=iters, log=log)
        out[f"{name}"] = float(J)
        out[f"{name}_start"] = float(hist[0])
        out[f"{name}_iters"] = len(hist) - 1
        out[f"{name}_seconds"] = time.time() - t0
        log(f"{cell}: {name}: {hist[0]:.4f} -> {J:.4f} ({len(hist) - 1} it, {time.time() - t0:.0f}s)")
    out["ti_best"] = max(out["ti_stored"], *[out[k] for k in starts])
    out["improvement"] = out["ti_best"] - out["ti_stored"]
    out["history_layer_stored"] = out["bstar"] - out["ti_stored"]
    out["history_layer_new"] = out["bstar"] - out["ti_best"]
    (R / f"entrada306_main_{cell}.json").write_text(json.dumps(out, indent=1))
    return cell


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--only", choices=("tiny", "main"), default=None)
    a = ap.parse_args()
    jobs = []
    if a.only in (None, "tiny") and not (R / "entrada306_tiny.csv").exists():
        jobs.append((tiny_task, None))
    if a.only in (None, "main"):
        for cell in ("X10", "X25", "X40", "XN200", "X400"):
            if not (R / f"entrada306_main_{cell}.json").exists():
                jobs.append((main_task, cell))
    # the longest first, so the two workers end together
    order = {"X400": 0, "XN200": 1, "X40": 2, "X25": 3, None: 4, "X10": 5}
    jobs.sort(key=lambda j: order[j[1]])
    print(f"{len(jobs)} jobs, {min(a.workers, 2)} workers")
    with Pool(max(1, min(a.workers, 2, len(jobs))), initializer=low_priority, maxtasksperchild=1) as pool:
        res = [pool.apply_async(f, (x,)) for f, x in jobs]
        for r in res:
            print("done", r.get(), flush=True)


if __name__ == "__main__":
    main()
