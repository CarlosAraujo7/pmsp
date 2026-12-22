"""
experiment/run_c2_drift_entrada311.py (Entrada 311, camada C2 redesenhada do plano da sexta revisao cega)
======================================================================================================
A camada do historico NAO se anula quando a qualidade oculta DERIVA? Na Entrada 310 a camada some com n porque o nivel acumulado
revela uma qualidade FIXA. Se q troca durante a execucao (cadeia de Markov com taxa h = lambda / T, lambda = numero esperado de
trocas por execucao, fixo quando n cresce), o nivel acumulado nao revela o valor ATUAL; o Bayes-otimo detecta a troca pela
historia recente em tempo o(n^2), a politica (t, i) nao.

Verdade multiplicativa (q em {0.3, 1, 3}, prior uniforme, troca uniforme para um dos outros dois), c = T / n^2 = 0.4,
n em {100, 200, 400}, lambda em {0 (controle estatico, mesmo codigo), 2, 8}. Para cada celula, tudo exato:
  O  = oraculo que conhece o q atual (pmsp/lo_drift.oracle_value_drift_nb);
  B  = Bayes-otimo com crenca sobre o q atual (pmsp/lo_drift.bayes_optimal_drift, G = 30);
  S  = melhor politica (t, i) (pmsp/lo_drift.ascend_drift_nb, 50 blocos, 300 iteracoes, dois pontos iniciais: miope com as tabelas
       medias e so' RLS_1; o melhor dos dois).
No maximo 2 workers, prioridade BelowNormal.
"""
from __future__ import annotations

import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
R = ROOT / "results"
C = 0.4
NS = (100, 200, 400)
LAMS = (0.0, 2.0, 8.0)
NBLOCKS, ITERS, G = 50, 300, 30


def low_priority():
    try:
        import psutil
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except Exception:
        pass


def run_job(job):
    low_priority()
    n, lam = job
    from pmsp import lo_drift as DR
    from pmsp import lo_misspec as MS
    t0 = time.time()
    T = int(round(C * n * n))
    h = lam / T
    w = np.full(3, 1 / 3)
    P1, P2 = MS.truth_tables(n, "mult")
    P1, P2 = np.ascontiguousarray(P1), np.ascontiguousarray(P2)
    K = DR.switch_matrix(3, h)
    O = float(DR.oracle_value_drift_nb(n, T, P1, P2, DR._init(n, w), K))
    P1m, P2m = (w[:, None] * P1).sum(0), (w[:, None] * P2).sum(0)
    starts = {"myopic_mean": np.repeat((P2m > P1m).astype(float)[None, :], NBLOCKS, axis=0), "all_rls1": np.zeros((NBLOCKS, n + 1))}
    S_by = {}
    for name, p0 in starts.items():
        S_by[name] = float(DR.ascend_drift_nb(n, T, P1, P2, w, h, p0, NBLOCKS, iters=ITERS)[0])
    t1 = time.time()
    B = float(DR.bayes_optimal_drift(n, T, P1, P2, w, h, G=G))
    S = max(S_by.values())
    out = dict(n=n, T=T, c=C, lam=lam, h=h, O=O, B=B, S=S, S_by_start=S_by, layer=B - S, O_minus_S=O - S, O_minus_B=O - B,
               seconds=time.time() - t0, seconds_bstar=time.time() - t1)
    (R / f"entrada311_n{n}_lam{lam:g}.json").write_text(json.dumps(out, indent=1))
    return out


def main():
    jobs = [(n, lam) for n in NS for lam in LAMS]
    jobs = [j for j in jobs if not (R / f"entrada311_n{j[0]}_lam{j[1]:g}.json").exists()]
    jobs.sort(key=lambda j: -j[0])
    print(f"{len(jobs)} jobs, 2 workers", flush=True)
    t0 = time.time()
    with Pool(2, initializer=low_priority) as pool:
        for o in pool.imap_unordered(run_job, jobs):
            print(f"[{time.time() - t0:6.0f}s] n={o['n']:4d} lam={o['lam']:<3g} O={o['O']:.3f} B={o['B']:.3f} S={o['S']:.3f} "
                  f"B-S={o['layer']:.3f} O-S={o['O_minus_S']:.3f} ({o['seconds']:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
