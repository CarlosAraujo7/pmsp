"""
experiment/run_cycle71_lab2_entrada308.py (Entrada 308, Ciclo 71: camada C3 do plano da quinta revisao cega)
==========================================================================================================
Segundo laboratorio: a variavel oculta muda a forma do retorno. Quatro verdades (pmsp/lo_misspec.truth_tables: mult, shape, both, add) x duas celulas (X25: n = 100, T = 2500; X40: n = 100,
T = 4000), q em {0,3; 1; 3} equiprovaveis. Por (verdade, celula):
  degraus exatos sob a verdade: oraculo (recalculado); B* e melhor (t, i) LIDOS da Entrada 307 (both, shape, add) e da Entrada 305 (mult), que os calcularam com as mesmas tabelas;
  aprendizes com a FORMA CERTA (tabelas verdadeiras por classe, os dois operadores informativos): kg_true, my_true;
  dados: as mesmas 500 execucoes de afinacao das Entradas 302-307 (sementes 300.000.000+, operador ao acaso), agora com as contagens dos dois operadores por execucao;
  modelo LIVRE DE FORMA (pmsp/lo_lab2.em_fit: K = 3 classes, 5 faixas de nivel, fixos antes de rodar): kg_em, my_em;
  politica (t, i) planejada no modelo EM (em_ti: 50 blocos, 300 iteracoes, pontos iniciais miope sob o modelo e so' RLS_1, escolha pelo valor sob o MODELO), avaliada exatamente sob a verdade;
  20.000 execucoes de teste pareadas (sementes 5.000.000+), as mesmas das Entradas 305 e 307.
Saidas: results/entrada308_{truth}_{cell}.json e entrada308_runs_{truth}_{cell}.npz. No maximo 2 workers, prioridade abaixo do normal; pula o que ja existe.
Uso: python -m experiment.run_cycle71_lab2_entrada308 [--workers 2]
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
CELLS = {"X25": (100, 2500), "X40": (100, 4000)}
TRUTHS = ("mult", "shape", "both", "add")
QV = np.array([0.3, 1.0, 3.0])
QP = np.full(3, 1 / 3)
N_TUNE, NREP, NBLOCKS, ITERS = 500, 20000, 50, 300
K_EM, NBINS = 3, 5
SEED_TUNE, SEED_TEST = 300_000_000, 5_000_000


def low_priority():
    try:
        import psutil
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except Exception:
        pass


def stored_rungs(truth, cell):
    """B*, (t, i) sob a verdade e os aprendizes de forma multiplicativa ja medidos (para comparar)."""
    if truth == "mult":
        import pandas as pd
        M = pd.read_csv(R / "entrada305_table_main.csv").set_index("cell")
        D = pd.read_csv(R / "entrada303_table.csv").set_index("cell")
        return dict(bstar=float(M.loc[cell, "bstar"]), ti=float(M.loc[cell, "ti"]), plugin_mult=float(D.loc[cell, "plugin"]),
                    kg_fit3_mult=float(M.loc[cell, "kg_fit3"]), kg_true_e305=float(M.loc[cell, "kg_true"]))
    d = json.loads((R / f"entrada307_{truth}_{cell}.json").read_text())
    return dict(bstar=d["bstar"], ti=d["ti"], plugin_mult=d["plugin"], kg_fit3_mult=d["kg_fit3_mean"])


def run_job(job):
    truth, cell = job
    from pmsp import lo_lab2 as L2
    from pmsp import lo_misspec as MS
    from pmsp import lo_ti as TI
    n, T = CELLS[cell]
    t0 = time.time()
    P1q, P2q = MS.truth_tables(n, truth, tuple(QV))
    tabs_true = MS.tabs_of(P1q, P2q)
    bt = TI.block_of(T, NBLOCKS)
    out = dict(truth=truth, cell=cell, n=n, T=T, tune_runs=N_TUNE, nrep=NREP, K=K_EM, nbins=NBINS)
    out["oracle"] = MS.oracle_value(n, T, P1q, P2q, QP)
    out.update(stored_rungs(truth, cell))
    a1, s1, a2, s2 = L2.sim_explore_runs_full(n, T, P1q, P2q, QP, N_TUNE, SEED_TUNE)
    fit = L2.em_fit(a1, s1, a2, s2, n, K=K_EM, nbins=NBINS)
    out.update(em_w=fit["w"].tolist(), em_g1=fit["g1"].tolist(), em_g2=fit["g2"].tolist(), em_ll=fit["ll"])
    tabs_em = [(np.ascontiguousarray(fit["M1"][z]), np.ascontiguousarray(fit["M2"][z])) for z in range(K_EM)]
    w = fit["w"]
    P1e = (w[:, None] * fit["M1"]).sum(0)
    P2e = (w[:, None] * fit["M2"]).sum(0)
    best = None
    for name, p0 in (("em_myopic", np.repeat((P2e > P1e).astype(float)[None, :], NBLOCKS, axis=0)), ("all_rls1", np.zeros((NBLOCKS, n + 1)))):
        Jhat, pib, hist = TI.ascend(n, T, tabs_em, w, p0, NBLOCKS, iters=ITERS)
        if best is None or Jhat > best[0]:
            best = (Jhat, pib, name)
    out["em_ti"] = float(TI.value_only(n, T, tabs_true, QP, best[1], bt))
    out["em_ti_model_value"] = float(best[0])
    out["em_ti_from"] = best[2]
    runs = {}
    runs["kg_true"] = L2.sim_learner_tab(n, T, P1q, P2q, QP, P1q, P2q, np.log(QP), 0, NREP, SEED_TEST)[0]
    runs["my_true"] = L2.sim_learner_tab(n, T, P1q, P2q, QP, P1q, P2q, np.log(QP), 2, NREP, SEED_TEST)[0]
    runs["kg_em"] = L2.sim_learner_tab(n, T, P1q, P2q, QP, fit["M1"], fit["M2"], np.log(w), 0, NREP, SEED_TEST)[0]
    runs["my_em"] = L2.sim_learner_tab(n, T, P1q, P2q, QP, fit["M1"], fit["M2"], np.log(w), 2, NREP, SEED_TEST)[0]
    for k, v in runs.items():
        out[f"{k}_mean"] = float(v.mean())
        out[f"{k}_se"] = float(v.std(ddof=1) / np.sqrt(len(v)))
    d = runs["kg_em"] - runs["my_em"]
    out["kg_em_minus_my_em_se"] = float(d.std(ddof=1) / np.sqrt(len(d)))
    out["history_layer"] = out["bstar"] - out["ti"]
    out["seconds"] = time.time() - t0
    np.savez_compressed(R / f"entrada308_runs_{truth}_{cell}.npz", **runs)
    (R / f"entrada308_{truth}_{cell}.json").write_text(json.dumps(out, indent=1))
    return f"{truth} {cell}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    low_priority()
    jobs = [(t, c) for c in ("X40", "X25") for t in TRUTHS if not (R / f"entrada308_{t}_{c}.json").exists()]
    print(f"{len(jobs)} jobs", flush=True)
    with Pool(max(1, min(a.workers, 2, len(jobs))), initializer=low_priority, maxtasksperchild=1) as pool:
        for msg in pool.imap_unordered(run_job, jobs):
            print("done", msg, flush=True)


if __name__ == "__main__":
    main()
