"""
experiment/run_cycle70_misspec_entrada307.py (Entrada 307, Ciclo 70: o KG ajustado com o modelo errado)
=====================================================================================================
Camada C1 do plano da quinta revisao cega. Tres verdades fora da forma do modelo ajustado (pmsp/lo_misspec.truth_tables: both, shape, add) em duas celulas (X25: n = 100, T = 2500; X40: n = 100, T = 4000),
q em {0,3; 1; 3} equiprovaveis. Por (verdade, celula):
  degraus exatos sob a verdade: oraculo; B* com os dois operadores informativos (G = 30); melhor (t, i) em 50 blocos (subida de gradiente, 300 iteracoes, pontos iniciais: miope das tabelas medias e a
  politica plug-in obtida abaixo; fica a melhor);
  dados: 500 execucoes de afinacao com operador ao acaso (sementes 300.000.000+), o modelo multiplicativo ajustado (pmsp/lo_plugin.estimate), atomos K = 3 e K = 5;
  politica plug-in (t, i) (K = 5, como na Entrada 302; pontos iniciais: miope sob o modelo ajustado e so' RLS_1; escolha pelo valor sob o modelo AJUSTADO), avaliada exatamente sob a verdade;
  aprendizes em 20.000 execucoes de teste pareadas (sementes 5.000.000+): KG e Bayes-miope com o modelo ajustado de 3 atomos (kg_fit3, my_fit3), KG com 5 atomos (kg_fit5), e a politica B* planejada no
  modelo ajustado de 3 atomos (bstar_fit3).
Saidas: results/entrada307_{truth}_{cell}.json e entrada307_runs_{truth}_{cell}.npz. No maximo 2 workers, prioridade abaixo do normal; pula o que ja existe.
Uso: python -m experiment.run_cycle70_misspec_entrada307 [--workers 2]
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
CELLS = {"X25": (100, 2500), "X40": (100, 4000)}
TRUTHS = ("both", "shape", "add")
QV = np.array([0.3, 1.0, 3.0])
QP = np.full(3, 1 / 3)
N_TUNE, NREP, NBLOCKS, ITERS, G = 500, 20000, 50, 300, 30
SEED_TUNE, SEED_TEST = 300_000_000, 5_000_000


def low_priority():
    try:
        import psutil
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except Exception:
        pass


def task(job):
    low_priority()
    truth, cell = job
    from pmsp import lo_matched as LM
    from pmsp import lo_misspec as MS
    from pmsp import lo_plugin as PL
    from pmsp import lo_ti as TI
    n, T = CELLS[cell]
    t0 = time.time()
    P1q, P2q = MS.truth_tables(n, truth, tuple(QV))
    tabs_true = MS.tabs_of(P1q, P2q)
    bt = TI.block_of(T, NBLOCKS)
    out = dict(truth=truth, cell=cell, n=n, T=T, tune_runs=N_TUNE, nrep=NREP)
    out["oracle"] = MS.oracle_value(n, T, P1q, P2q, QP)
    out["bstar"] = MS.bayes_optimal_value_tables(n, T, P1q, P2q, QP, G=G)
    # data and the fitted multiplicative model
    a2, s2, a1, s1 = MS.sim_explore_runs_gen(n, T, P1q, P2q, QP, N_TUNE, SEED_TUNE)
    P1m, f, qhat = PL.estimate(a2, s2, a1, s1)
    P1m, f = np.ascontiguousarray(P1m), np.ascontiguousarray(f)
    qa3, w3 = PL.atoms(qhat, 3)
    qa5, w5 = PL.atoms(qhat, 5)
    out.update(atoms3=[float(x) for x in qa3], atoms5=[float(x) for x in qa5])
    # plug-in (t, i) policy (K = 5), chosen by its value under the FITTED model, evaluated exactly under the truth
    tabs_hat = PL.plugin_tabs(P1m, f, qa5)
    P2m = sum(wq * P2h for (_, P2h), wq in zip(tabs_hat, w5))
    best = None
    for name, p0 in (("plugin_myopic", np.repeat((P2m > P1m).astype(float)[None, :], NBLOCKS, axis=0)), ("all_rls1", np.zeros((NBLOCKS, n + 1)))):
        Jhat, pib, hist = TI.ascend(n, T, tabs_hat, w5, p0, NBLOCKS, iters=ITERS)
        if best is None or Jhat > best[0]:
            best = (Jhat, pib, name)
    out["plugin"] = float(TI.value_only(n, T, tabs_true, QP, best[1], bt))
    out["plugin_from"] = best[2]
    # best (t, i) under the truth
    tis = {}
    for name, p0 in (("mean_myopic", MS.start_mean_myopic(n, NBLOCKS, P1q, P2q, QP)), ("plugin_policy", best[1])):
        J, pib, hist = TI.ascend(n, T, tabs_true, QP, p0, NBLOCKS, iters=ITERS)
        tis[name] = float(J)
        out[f"ti_{name}"] = float(J)
    out["ti"] = max(tis.values())
    out["ti_seconds_total"] = time.time() - t0
    # learners on the fitted model, paired test runs
    runs = {}
    runs["kg_fit3"] = MS.sim_learner_gen(n, T, P1q, P2q, QP, P1m, f, qa3, np.log(w3), 0, NREP, SEED_TEST)[0]
    runs["my_fit3"] = MS.sim_learner_gen(n, T, P1q, P2q, QP, P1m, f, qa3, np.log(w3), 2, NREP, SEED_TEST)[0]
    runs["kg_fit5"] = MS.sim_learner_gen(n, T, P1q, P2q, QP, P1m, f, qa5, np.log(w5), 0, NREP, SEED_TEST)[0]
    lut = LM.grid_lut(G)
    vfit, bits = LM.bayes_fit_policy(n, T, P1m, f, qa3, w3, G=G)
    Pqh = np.ascontiguousarray(np.minimum(1.0, qa3[:, None] * f[None, :]))
    runs["bstar_fit3"] = MS.sim_policy_bits_gen(n, T, P1q, P2q, QP, Pqh, np.log(w3), bits, lut, G, NREP, SEED_TEST)[0]
    out["bstar_fit3_model_value"] = vfit
    del bits
    gc.collect()
    for k, v in runs.items():
        out[f"{k}_mean"] = float(v.mean())
        out[f"{k}_se"] = float(v.std(ddof=1) / np.sqrt(len(v)))
    out["history_layer"] = out["bstar"] - out["ti"]
    out["seconds"] = time.time() - t0
    np.savez_compressed(R / f"entrada307_runs_{truth}_{cell}.npz", **runs)
    (R / f"entrada307_{truth}_{cell}.json").write_text(json.dumps(out, indent=1))
    return f"{truth} {cell}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    jobs = [(t, c) for c in ("X40", "X25") for t in TRUTHS if not (R / f"entrada307_{t}_{c}.json").exists()]
    print(f"{len(jobs)} jobs", flush=True)
    with Pool(max(1, min(a.workers, 2, len(jobs))), initializer=low_priority, maxtasksperchild=1) as pool:
        for r in pool.imap_unordered(task, jobs):
            print("done", r, flush=True)


if __name__ == "__main__":
    main()
