"""
experiment/run_cycle63_lo_info_entrada300.py (Entrada 300, Ciclo 63: laboratorio 2, a escada de informacao)
==========================================================================================================
Bateria REGISTRADA (previsoes e hashes em results/entrada300_predictions.csv e results/entrada300_prereg_hashes.txt ANTES de rodar) que responde as perguntas da terceira revisao cega sobre o laboratorio com
qualidade oculta: quanto do ganho dos aprendizes e' realimentacao de ESTADO (alcancavel offline), quanto e' aprendizado em execucao, e quanto disso um aprendiz SEM a estrutura de presente consegue.

Celulas: X10, X25, X40 (n = 100; T = 1.000, 2.500, 4.000), XN200 (n = 200, T = 16.000), X400 (n = 400, T = 64.000); q em {0,3; 1; 3} equiprovaveis no RLS_2.
Estagios:
  exact   degraus EXATOS por celula: cronograma de tempo validado e oraculo informado (dos CSVs exatos das Entradas 292/295), o OTIMO BAYESIANO B* (pmsp/lo_bamdp.py, grade G = 30) e a melhor politica offline (t, i)
          em 50 blocos de tempo (pmsp/lo_ti.py; dois pontos iniciais: o cronograma e a politica miope da media das classes; fica a melhor)       -> results/entrada300_exact_{cell}.json, entrada300_ti_policy_{cell}.npy
  learn   afinacao (execucoes com operador ao acaso, sementes 300.000.000+: tabelas suavizadas para o ratio_ts e medias por faixa para o ctx_eb), validacao da forca s da previa do ctx_eb em {2, 20, 200}
          (sementes 301.000.000+), e teste dos tres aprendizes novos (pmsp/lo_ctx.py: ctx_ts, ctx_eb, ratio_ts) nas MESMAS repeticoes pareadas das Entradas 292/295 (semente 5.000.000+; 20.000 repeticoes,
          4.000 em X400), mais a validacao do pareamento (RLS_1 fixo igual ao gravado nas primeiras 500 repeticoes)        -> results/entrada300_learn_{cell}.json, entrada300_runs_{cell}.npz
Uso: python -m experiment.run_cycle63_lo_info_entrada300 --stage exact|learn [--cells X10,X25] [--workers 4]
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
QV = np.array([0.3, 1.0, 3.0])
QP = np.array([1 / 3, 1 / 3, 1 / 3])
NBLOCKS = 50
TI_ITERS = 300
G_BAMDP = 30
NBINS = 10
S_GRID = (2.0, 20.0, 200.0)
SEED_TEST = 5_000_000
SEED_TUNE = 300_000_000
SEED_VAL = 301_000_000
N_TUNE = {"X10": 500, "X25": 500, "X40": 500, "XN200": 500, "X400": 200}
N_VAL = {"X10": 2000, "X25": 2000, "X40": 2000, "XN200": 1000, "X400": 400}


def low_priority():
    try:
        import psutil
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except Exception:
        pass


def stored(cell):
    f = R / (f"entrada295_lo_runs_{cell}.npz" if cell == "X10" else f"entrada292_lo_runs_{cell}.npz")
    return dict(np.load(f))


def exact_row(cell):
    import pandas as pd
    E = pd.concat([pd.read_csv(R / f) for f in ("entrada292_lo_exact.csv", "entrada292b_lo_exact.csv", "entrada295_lo_exact.csv")]).drop_duplicates("cell").set_index("cell")
    return E.loc[cell]


def host_tables(n):
    from pmsp import lo_exact as LX
    Pimp, _ = LX.tables(n, [1, 2])
    return np.ascontiguousarray(Pimp[0]), np.ascontiguousarray(Pimp[1])


# ---------------------------------------------------------------------------------------------------------------- exact
def exact_task(cell):
    low_priority()
    from pmsp import lo_bamdp as BA
    from pmsp import lo_ti as TI
    n, T = CELLS[cell]
    logf = open(R / "_scratch_probe" / f"entrada300_exact_{cell}.log", "w")

    def log(s):
        logf.write(s + "\n"); logf.flush()
    r = exact_row(cell)
    out = dict(cell=cell, n=n, T=T, sched=float(r.sched), informed=float(r.dyn_informed), class_myopic=float(r.dyn_class))
    t0 = time.time()
    out["bstar"] = float(BA.bayes_optimal_value(n, T, QV, QP, G=G_BAMDP))
    out["bstar_seconds"] = time.time() - t0
    log(f"{cell}: B* = {out['bstar']:.4f} ({out['bstar_seconds']:.0f}s)")
    tabs = TI.tables_q(n, QV)
    starts = {"schedule": TI.start_schedule(n, NBLOCKS, T, float(int(r.sched_a1)), float(int(r.sched_a2)), int(r.sched_s)),
              "class_myopic": TI.start_class_myopic(n, NBLOCKS, QV, QP)}
    best = None
    for name, p0 in starts.items():
        t0 = time.time()
        log(f"{cell}: start {name}")
        J, pib, hist = TI.ascend(n, T, tabs, QP, p0, NBLOCKS, iters=TI_ITERS, log=log)
        out[f"ti_{name}"] = float(J)
        out[f"ti_{name}_start"] = float(hist[0])
        out[f"ti_{name}_iters"] = len(hist) - 1
        out[f"ti_{name}_seconds"] = time.time() - t0
        log(f"{cell}: start {name}: J0 = {hist[0]:.4f} -> J = {J:.4f} ({len(hist) - 1} iterations, {time.time() - t0:.0f}s)")
        if best is None or J > best[0]:
            best = (J, pib, name)
    out["ti"] = float(best[0])
    out["ti_from"] = best[2]
    np.save(R / f"entrada300_ti_policy_{cell}.npy", best[1])
    (R / f"entrada300_exact_{cell}.json").write_text(json.dumps(out, indent=1))
    log(f"{cell}: DONE {json.dumps(out)}")
    logf.close()
    return cell


# ---------------------------------------------------------------------------------------------------------------- learners
def learn_task(cell):
    low_priority()
    from pmsp import lo_ctx as LC
    n, T = CELLS[cell]
    P1, P2 = host_tables(n)
    st = stored(cell)
    nrep = len(st["rand"])
    rg, lp = LC.ratio_grid()
    flat = np.ones((2, NBINS))
    dummyP = np.zeros(n + 1)
    out = dict(cell=cell, n=n, T=T, nrep=nrep, nbins=NBINS)
    # pairing check
    m = min(500, nrep)
    f0, _ = LC.sim_ctx(n, T, P1, P2, QV, QP, 0, 0, NBINS, flat, flat, dummyP, dummyP, rg, lp, m, SEED_TEST)
    out["pairing_fixed0_equal"] = bool(np.allclose(f0, st["fixed0"][:m], atol=1e-4, rtol=0))
    # tuning runs (operator at random)
    att, suc = LC.sim_explore(n, T, P1, P2, QV, QP, N_TUNE[cell], SEED_TUNE)
    tab = LC.smooth_tables(att, suc)
    means = LC.bin_means(att, suc, n, NBINS)
    out["tune_runs"] = N_TUNE[cell]
    out["tune_max_abs_err_P1"] = float(np.max(np.abs(tab[0, :n] - P1[:n])))
    # EB strength by validation
    val = {}
    for s in S_GRID:
        a0, b0 = s * means, s * (1.0 - means)
        fv, _ = LC.sim_ctx(n, T, P1, P2, QV, QP, 2, 0, NBINS, a0, b0, dummyP, dummyP, rg, lp, N_VAL[cell], SEED_VAL)
        val[str(s)] = float(fv.mean())
    s_star = float(max(S_GRID, key=lambda s: val[str(s)]))
    out["eb_validation"] = val
    out["eb_s"] = s_star
    # test
    runs = {}
    runs["ctx_ts"], a_ctx = LC.sim_ctx(n, T, P1, P2, QV, QP, 1, 0, NBINS, flat, flat, dummyP, dummyP, rg, lp, nrep, SEED_TEST)
    runs["ctx_eb"], a_eb = LC.sim_ctx(n, T, P1, P2, QV, QP, 2, 0, NBINS, s_star * means, s_star * (1.0 - means), dummyP, dummyP, rg, lp, nrep, SEED_TEST)
    runs["ratio_ts"], a_rt = LC.sim_ctx(n, T, P1, P2, QV, QP, 3, 0, NBINS, flat, flat, np.ascontiguousarray(tab[0]), np.ascontiguousarray(tab[1]), rg, lp, nrep, SEED_TEST)
    for k, a in (("ctx_ts", a_ctx), ("ctx_eb", a_eb), ("ratio_ts", a_rt)):
        out[f"{k}_mean"] = float(runs[k].mean())
        out[f"{k}_se"] = float(runs[k].std(ddof=1) / np.sqrt(nrep))
        out[f"{k}_a1_share"] = float(a.sum() / (nrep * T))
    np.savez_compressed(R / f"entrada300_runs_{cell}.npz", **runs)
    (R / f"entrada300_learn_{cell}.json").write_text(json.dumps(out, indent=1))
    return cell


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["exact", "learn"])
    ap.add_argument("--cells", default=",".join(CELLS))
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    cells = [c for c in a.cells.split(",") if c]
    (R / "_scratch_probe").mkdir(exist_ok=True)
    fn = exact_task if a.stage == "exact" else learn_task
    order = sorted(cells, key=lambda c: -CELLS[c][1] * CELLS[c][0])          # the longest first
    with Pool(min(a.workers, len(order)), initializer=low_priority) as pool:
        for c in pool.imap_unordered(fn, order):
            print(f"{a.stage} {c} done", flush=True)
    print(f"STAGE {a.stage} COMPLETE", flush=True)


if __name__ == "__main__":
    main()
