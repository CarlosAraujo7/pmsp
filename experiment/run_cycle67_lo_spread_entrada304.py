"""
experiment/run_cycle67_lo_spread_entrada304.py (Entrada 304, Ciclo 67)
=====================================================================
VARREDURA DE INFORMATIVIDADE do laboratorio LeadingOnes com qualidade oculta (quarta revisao cega, critica K2): q em {1/s, 1, s}, equiprovaveis, multiplica a P(melhora) do RLS_2, com o espalhamento
s em {1,5; 3; 10; 30}, n = 100 e T em {1000, 2500, 4000} (c = T/n^2 = 0,10; 0,25; 0,40): 12 celulas. Por celula:
  degraus exatos   cronograma de uma troca (201 instantes), politica de nivel com as tabelas medias, melhor (t, i) em 50 blocos (subida de gradiente exata, pontos iniciais: o cronograma e a miope de classe;
                   escolhe a de maior valor), B* (DP exata, G = 30) e o oraculo informado;
  aprendizes       Thompson e Bayes-miope com o modelo verdadeiro (20.000 repeticoes pareadas, semente 5.000.000+);
  por dados        o B*_fit3: politica de Bayes otima planejada sobre o modelo ajustado de 3 atomos (pmsp/lo_plugin.py, pmsp/lo_matched.py; 500 execucoes de afinacao, semente 300.000.000+), simulada nas
                   mesmas repeticoes.
Saida: results/entrada304_cell_{T}_{s}.json e entrada304_runs_{T}_{s}.npz. Prioridade abaixo do normal.
Uso: python -m experiment.run_cycle67_lo_spread_entrada304 [--workers 4]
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
N = 100
TS_ = (1000, 2500, 4000)
SPREADS = (1.5, 3.0, 10.0, 30.0)
NREP, N_TUNE, NBLOCKS, ITERS, G, NBINS = 20_000, 500, 50, 300, 30, 10
SEED_TEST, SEED_TUNE = 5_000_000, 300_000_000


def low_priority():
    try:
        import psutil
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except Exception:
        pass


def tag(T, s):
    return f"{T}_{s:g}"


def task(arg):
    low_priority()
    T, s = arg
    from pmsp import lo_bamdp as BA
    from pmsp import lo_ctx as LC
    from pmsp import lo_exact as LX
    from pmsp import lo_matched as LM
    from pmsp import lo_plugin as PL
    from pmsp import lo_ti as TI
    n = N
    QV = np.array([1.0 / s, 1.0, s])
    QP = np.full(3, 1.0 / 3)
    t0 = time.time()
    Pl = [LX.tables(n, (1, 2), q1=float(q))[0] for q in QV]
    L = LX.class_ladder(n, T, Pl, QP, n_switch=201)
    sched, (a1, a2, sw) = L["switch_time"]
    out = dict(T=T, s=s, n=n, c=T / n ** 2, qvals=[float(x) for x in QV], schedule=float(sched), schedule_policy=[int(a1), int(a2), int(sw)], level_class=float(L["dynamic_class"]),
               oracle=float(L["dynamic_informed"]), fixed=[float(x) for x in L["fixed"]])
    tabs = TI.tables_q(n, QV)
    best = None
    for name, p0 in (("schedule", TI.start_schedule(n, NBLOCKS, T, float(a1), float(a2), int(sw))), ("class_myopic", TI.start_class_myopic(n, NBLOCKS, QV, QP))):
        J, pib, hist = TI.ascend(n, T, tabs, QP, p0, NBLOCKS, iters=ITERS)
        out[f"ti_{name}"] = float(J)
        if best is None or J > best[0]:
            best = (J, name, pib)
    out["ti"], out["ti_from"] = float(best[0]), best[1]
    np.save(R / f"entrada304_ti_policy_{tag(T, s)}.npy", best[2])
    out["bstar"] = float(BA.bayes_optimal_value(n, T, QV, QP, G=G))
    Pimp, _ = LX.tables(n, [1, 2])
    P1, P2 = np.ascontiguousarray(Pimp[0]), np.ascontiguousarray(Pimp[1])
    flat = np.ones((2, NBINS))
    runs = {}
    runs["thompson"] = LC.sim_ctx(n, T, P1, P2, QV, QP, 3, 0, NBINS, flat, flat, P1, P2, QV, np.log(QP), NREP, SEED_TEST)[0]
    runs["myopic"] = LM.sim_myopic_model(n, T, P1, P2, QV, QP, P1, P2, QV, np.log(QP), NREP, SEED_TEST)[0]
    a2_, s2_, a1_, s1_ = PL.sim_explore_runs(n, T, P1, P2, QV, QP, N_TUNE, SEED_TUNE)
    P1m, f, qhat = PL.estimate(a2_, s2_, a1_, s1_)
    P1m, f = np.ascontiguousarray(P1m), np.ascontiguousarray(f)
    qa3, w3 = PL.atoms(qhat, 3)
    vfit, bits = LM.bayes_fit_policy(n, T, P1m, f, qa3, w3, G=G)
    Pqh = np.ascontiguousarray(np.minimum(1.0, qa3[:, None] * f[None, :]))
    runs["bstar_fit3"] = LM.sim_policy_bits(n, T, P1, P2, QV, QP, Pqh, np.log(w3), bits, LM.grid_lut(G), G, NREP, SEED_TEST)[0]
    out["atoms3"] = [float(x) for x in qa3]
    out["bstar_fit3_model_value"] = float(vfit)
    for k, v in runs.items():
        out[f"{k}_mean"] = float(v.mean())
        out[f"{k}_se"] = float(v.std(ddof=1) / np.sqrt(len(v)))
    out["seconds"] = time.time() - t0
    np.savez_compressed(R / f"entrada304_runs_{tag(T, s)}.npz", **runs)
    (R / f"entrada304_cell_{tag(T, s)}.json").write_text(json.dumps(out, indent=1))
    return tag(T, s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    jobs = sorted([(T, s) for T in TS_ for s in SPREADS], key=lambda j: -j[0])
    with Pool(min(a.workers, len(jobs)), initializer=low_priority) as pool:
        for r in pool.imap_unordered(task, jobs):
            print(f"{r} done", flush=True)
    print("ENTRY 304 COMPLETE", flush=True)


if __name__ == "__main__":
    main()
