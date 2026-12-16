"""
experiment/run_cycle66_lo_matched_entrada303.py (Entrada 303, Ciclo 66)
=====================================================================
Duas partes, nas cinco celulas da Entrada 300:
  matched  com as MESMAS execucoes de afinacao da Entrada 302 (sementes 300.000.000+, 500 execucoes; 200 em X400) e o MESMO modelo ajustado (pmsp/lo_plugin.py): aprendizes ONLINE com o modelo ajustado
           (Thompson e Bayes-miope, prior de 5 e de 3 atomos) e a politica de Bayes otima sob o modelo ajustado de 3 atomos (pmsp/lo_matched.py), simulados nas repeticoes pareadas de teste (semente 5.000.000+,
           o mesmo numero de repeticoes da Entrada 300); controles: ratio_ts (a mesma afinacao, prior plana; deve reproduzir a Entrada 300 repeticao a repeticao), Thompson e Bayes-miope com o modelo verdadeiro,
           e o B* verdadeiro simulado pela mesma rotina de bits (validacao contra o B* exato).
  refine   a politica (t, i) do modelo verdadeiro da Entrada 300 (50 blocos) refinada para 100 e 200 blocos (250 em X25, para que os blocos se alinhem com T), partindo da politica gravada; valor exato.
Saida: results/entrada303_matched_{cell}.json, entrada303_runs_{cell}.npz, entrada303_refine_{cell}_{B}.json. Prioridade abaixo do normal.
Uso: python -m experiment.run_cycle66_lo_matched_entrada303 [--workers 4]
"""
from __future__ import annotations

import argparse
import gc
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
REFINE = {"X10": (100, 200), "X25": (100, 250), "X40": (100, 200), "XN200": (100, 200), "X400": (100, 200)}
QV = np.array([0.3, 1.0, 3.0])
QP = np.full(3, 1 / 3)
SEED_TUNE, SEED_TEST, NBINS, G, ITERS = 300_000_000, 5_000_000, 10, 30, 300


def low_priority():
    try:
        import psutil
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except Exception:
        pass


def matched_task(cell):
    low_priority()
    from experiment.run_cycle63_lo_info_entrada300 import host_tables
    from pmsp import lo_ctx as LC
    from pmsp import lo_matched as LM
    from pmsp import lo_plugin as PL
    n, T = CELLS[cell]
    P1, P2 = host_tables(n)
    st = np.load(R / f"entrada300_runs_{cell}.npz")
    nrep = len(st["ratio_ts"])
    t0 = time.time()
    a2, s2, a1, s1 = PL.sim_explore_runs(n, T, P1, P2, QV, QP, N_TUNE[cell], SEED_TUNE)
    P1m, f, qhat = PL.estimate(a2, s2, a1, s1)
    P1m, f = np.ascontiguousarray(P1m), np.ascontiguousarray(f)
    qa5, w5 = PL.atoms(qhat, 5)
    qa3, w3 = PL.atoms(qhat, 3)
    att, suc = LC.sim_explore(n, T, P1, P2, QV, QP, N_TUNE[cell], SEED_TUNE)
    tab = LC.smooth_tables(att, suc)
    rg, lp = LC.ratio_grid()
    flat = np.ones((2, NBINS))
    runs = {}
    runs["ratio_ts"] = LC.sim_ctx(n, T, P1, P2, QV, QP, 3, 0, NBINS, flat, flat, np.ascontiguousarray(tab[0]), np.ascontiguousarray(tab[1]), rg, lp, nrep, SEED_TEST)[0]
    for K, qa, w in ((5, qa5, w5), (3, qa3, w3)):
        runs[f"ts_fit{K}"] = LC.sim_ctx(n, T, P1, P2, QV, QP, 3, 0, NBINS, flat, flat, P1m, f, qa, np.log(w), nrep, SEED_TEST)[0]
        runs[f"my_fit{K}"] = LM.sim_myopic_model(n, T, P1, P2, QV, QP, P1m, f, qa, np.log(w), nrep, SEED_TEST)[0]
    runs["ts_true"] = LC.sim_ctx(n, T, P1, P2, QV, QP, 3, 0, NBINS, flat, flat, P1, P2, QV, np.log(QP), nrep, SEED_TEST)[0]
    runs["my_true"] = LM.sim_myopic_model(n, T, P1, P2, QV, QP, P1, P2, QV, np.log(QP), nrep, SEED_TEST)[0]
    out = dict(cell=cell, n=n, T=T, nrep=nrep, tune_runs=N_TUNE[cell], atoms5=[float(x) for x in qa5], atoms3=[float(x) for x in qa3],
               ratio_ts_equal_entry300=bool(np.allclose(runs["ratio_ts"], st["ratio_ts"])))
    lut = LM.grid_lut(G)
    vfit, bits = LM.bayes_fit_policy(n, T, P1m, f, qa3, w3, G=G)
    Pqh = np.ascontiguousarray(np.minimum(1.0, qa3[:, None] * f[None, :]))
    runs["bstar_fit3"] = LM.sim_policy_bits(n, T, P1, P2, QV, QP, Pqh, np.log(w3), bits, lut, G, nrep, SEED_TEST)[0]
    out["bstar_fit3_model_value"] = vfit
    del bits
    gc.collect()
    vtrue, bits = LM.bayes_fit_policy(n, T, P1, P2, QV, QP, G=G)
    PqT = np.ascontiguousarray(np.minimum(1.0, QV[:, None] * P2[None, :]))
    runs["bstar_true_sim"] = LM.sim_policy_bits(n, T, P1, P2, QV, QP, PqT, np.log(QP), bits, lut, G, nrep, SEED_TEST)[0]
    out["bstar_exact"] = vtrue
    del bits
    gc.collect()
    for k, v in runs.items():
        out[f"{k}_mean"] = float(v.mean())
        out[f"{k}_se"] = float(v.std(ddof=1) / np.sqrt(len(v)))
    out["seconds"] = time.time() - t0
    np.savez_compressed(R / f"entrada303_runs_{cell}.npz", **runs)
    (R / f"entrada303_matched_{cell}.json").write_text(json.dumps(out, indent=1))
    return f"matched {cell}"


def refine_task(arg):
    low_priority()
    cell, B = arg
    from pmsp import lo_matched as LM
    from pmsp import lo_ti as TI
    n, T = CELLS[cell]
    tabs = TI.tables_q(n, QV)
    p50 = np.load(R / f"entrada300_ti_policy_{cell}.npy")
    v50 = TI.value_only(n, T, tabs, QP, p50, TI.block_of(T, p50.shape[0]))
    p0 = LM.upsample(p50, T, B)
    t0 = time.time()
    J, pib, hist = TI.ascend(n, T, tabs, QP, p0, B, iters=ITERS)
    out = dict(cell=cell, n=n, T=T, nblocks=B, value_50=float(v50), value_start=float(hist[0]), value=float(J), iters=len(hist) - 1, seconds=time.time() - t0)
    np.save(R / f"entrada303_ti_policy_{cell}_{B}.npy", pib)
    (R / f"entrada303_refine_{cell}_{B}.json").write_text(json.dumps(out, indent=1))
    return f"refine {cell} {B}"


def run(job):
    kind, arg = job
    return matched_task(arg) if kind == "matched" else refine_task(arg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    size = lambda c: CELLS[c][0] * CELLS[c][1]
    jobs = [("refine", (c, B)) for c in CELLS for B in REFINE[c]] + [("matched", c) for c in CELLS]
    jobs = [j for j in jobs if not (j[0] == "matched" and j[1] == "X400")]
    jobs.sort(key=lambda j: -size(j[1] if j[0] == "matched" else j[1][0]))
    jobs.insert(0, ("matched", "X400"))                       # the largest job first (about 1.6 GB of policy bits, freed before the second B*)
    with Pool(min(a.workers, len(jobs)), initializer=low_priority) as pool:
        for r in pool.imap_unordered(run, jobs):
            print(f"{r} done", flush=True)
    print("ENTRY 303 COMPLETE", flush=True)


if __name__ == "__main__":
    main()
