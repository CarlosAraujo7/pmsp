"""
experiment/run_cycle68_lo_horizon_entrada305.py (Entrada 305, Ciclo 68: aprendizes conscientes do horizonte, item C3 da quarta revisao cega)
=========================================================================================================================================
O knowledge gradient (KG) e o IDS de pmsp/lo_horizon.py, com o Bayes-miope como validacao, nas repeticoes pareadas de teste
(semente 5.000.000+):
  main    as cinco celulas da Entrada 300 (q em {0,3; 1; 3}), o mesmo numero de repeticoes da Entrada 300, com tres modelos:
          'true' (P1, P2, os tres q, prior uniforme), 'fit3' e 'fit5' (o modelo ajustado da Entrada 302/303 com as MESMAS execucoes de
          afinacao, sementes 300.000.000+, 500 execucoes; 200 em X400; atomos = tercis/quintis de log q_r). Validacao: o Bayes-miope
          deve reproduzir my_true, my_fit3 e my_fit5 da Entrada 303 repeticao a repeticao.
  spread  as doze celulas da Entrada 304 (n = 100, T em {1000, 2500, 4000}, q em {1/s, 1, s}), 20.000 repeticoes, modelo verdadeiro e
          modelo ajustado de 3 atomos (as mesmas 500 execucoes de afinacao da Entrada 304). Validacao: o Bayes-miope verdadeiro deve
          reproduzir o 'myopic' da Entrada 304.
Saida: results/entrada305_{kind}_{cell}.json e entrada305_runs_{kind}_{cell}.npz. Prioridade abaixo do normal; 2 workers por padrao.
Uso: python -m experiment.run_cycle68_lo_horizon_entrada305 [--workers 2]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
R = ROOT / "results"
CELLS = {"X10": (100, 1000), "X25": (100, 2500), "X40": (100, 4000), "XN200": (200, 16000), "X400": (400, 64000)}
N_TUNE = {"X10": 500, "X25": 500, "X40": 500, "XN200": 500, "X400": 200}
QV = np.array([0.3, 1.0, 3.0])
QP = np.full(3, 1 / 3)
TS_ = (1000, 2500, 4000)
SPREADS = (1.5, 3.0, 10.0, 30.0)
SEED_TUNE, SEED_TEST, NREP_SPREAD, N_TUNE_SPREAD = 300_000_000, 5_000_000, 20_000, 500


def low_priority():
    try:
        import psutil
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except Exception:
        pass


def stag(T, s):
    return f"{T}_{s:g}"


def _tables(n):
    from pmsp import lo_exact as LX
    Pimp, _ = LX.tables(n, [1, 2])
    return np.ascontiguousarray(Pimp[0]), np.ascontiguousarray(Pimp[1])


def _learners(n, T, P1, P2, qv, qp, P1m, f, qa, logw, nrep, prefix, runs):
    from pmsp import lo_horizon as LH
    for name, ag in LH.AGENTS.items():
        runs[f"{name}_{prefix}"] = LH.sim_horizon(n, T, P1, P2, qv, qp, P1m, f, qa, logw, ag, nrep, SEED_TEST)[0]


def task(job):
    low_priority()
    from pmsp import lo_plugin as PL
    kind, key = job
    t0 = time.time()
    runs = {}
    if kind == "main":
        n, T = CELLS[key]
        qv, qp = QV, QP
        nrep = len(np.load(R / f"entrada300_runs_{key}.npz")["ratio_ts"])
        ntune, models = N_TUNE[key], (3, 5)
    else:
        T, s = key
        n = 100
        qv, qp = np.array([1.0 / s, 1.0, s]), np.full(3, 1.0 / 3)
        nrep, ntune, models = NREP_SPREAD, N_TUNE_SPREAD, (3,)
        key = stag(T, s)
    P1, P2 = _tables(n)
    _learners(n, T, P1, P2, qv, qp, P1, P2, qv, np.log(qp), nrep, "true", runs)
    a2, s2, a1, s1 = PL.sim_explore_runs(n, T, P1, P2, qv, qp, ntune, SEED_TUNE)
    P1m, f, qhat = PL.estimate(a2, s2, a1, s1)
    P1m, f = np.ascontiguousarray(P1m), np.ascontiguousarray(f)
    out = dict(kind=kind, cell=key, n=n, T=T, nrep=nrep, tune_runs=ntune, qvals=[float(x) for x in qv])
    for K in models:
        qa, w = PL.atoms(qhat, K)
        out[f"atoms{K}"] = [float(x) for x in qa]
        _learners(n, T, P1, P2, qv, qp, P1m, f, qa, np.log(w), nrep, f"fit{K}", runs)
    if kind == "main":
        ref = np.load(R / f"entrada303_runs_{key}.npz")
        out["myopic_equal_entry303"] = {m: bool(np.array_equal(runs[f"myopic_{m}"], ref[f"my_{m}"])) for m in ("true", "fit3", "fit5")}
    else:
        ref = np.load(R / f"entrada304_runs_{key}.npz")
        out["myopic_equal_entry304"] = bool(np.array_equal(runs["myopic_true"], ref["myopic"]))
    for k, v in runs.items():
        out[f"{k}_mean"] = float(v.mean())
        out[f"{k}_se"] = float(v.std(ddof=1) / np.sqrt(len(v)))
    out["seconds"] = time.time() - t0
    np.savez_compressed(R / f"entrada305_runs_{kind}_{key}.npz", **runs)
    (R / f"entrada305_{kind}_{key}.json").write_text(json.dumps(out, indent=1))
    return f"{kind} {key}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    jobs = [("main", "X400"), ("main", "XN200")] + [("main", c) for c in ("X10", "X25", "X40")] + [("spread", (T, s)) for T in TS_ for s in SPREADS]
    def done(j):
        k = j[1] if j[0] == "main" else stag(*j[1])
        return (R / f"entrada305_{j[0]}_{k}.json").exists()
    jobs = [j for j in jobs if not done(j)]
    with Pool(min(a.workers, len(jobs)), initializer=low_priority, maxtasksperchild=1) as pool:
        for r in pool.imap_unordered(task, jobs):
            print(f"{r} done", flush=True)
    print("ENTRY 305 COMPLETE", flush=True)


if __name__ == "__main__":
    main()
