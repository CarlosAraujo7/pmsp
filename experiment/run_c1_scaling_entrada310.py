"""
experiment/run_c1_scaling_entrada310.py (Entrada 310, camada C1 do plano da sexta revisao cega)
===============================================================================================
Escala da camada do historico com n. Proposicao a testar: com T = c n^2 e q de suporte finito, o estado (t, i) acaba revelando q,
logo O - S -> 0 e a camada do historico B - S (<= O - S) se anula quando n cresce.

Para cada verdade, c e n em {100, 200, 400, 800, 1600}:
  O      = oraculo exato (pmsp/lo_misspec.oracle_value);
  band   = valor exato da politica (t, i) de faixas (pmsp/lo_scaling.band_value; 200 blocos depois da sonda),
           o melhor entre as sondas t0 = floor(n^a), a em {1.0, 1.25, 1.5} (valores exatos, sem ruido: escolher o melhor e' otimizar, nao selecionar no teste);
  gap    = O - band, um LIMITE SUPERIOR de O - S e portanto da camada do historico.
Celulas confirmatórias: mult com c em {0.1, 0.25}; shape, both e add com c = 0.25.
O piloto exploratorio (mult, c = 0.4, a em {1.25, 1.5, 1.75}) esta divulgado no pre-registro e tambem e' recalculado aqui com a grade registrada.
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
NS = (100, 200, 400, 800, 1600)
AS = (1.0, 1.25, 1.5)
NBLOCKS = 200
CELLS = [("mult", 0.1), ("mult", 0.25), ("mult", 0.4), ("shape", 0.25), ("both", 0.25), ("add", 0.25)]


def low_priority():
    try:
        import psutil
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except Exception:
        pass


def run_job(job):
    low_priority()
    truth, c, n = job
    from pmsp import lo_misspec as MS
    from pmsp import lo_scaling as SC
    t0 = time.time()
    T = int(round(c * n * n))
    w = np.full(3, 1 / 3)
    P1, P2 = MS.truth_tables(n, truth)
    O = MS.oracle_value(n, T, P1, P2, w)
    vals = {}
    for a in AS:
        v, _, _ = SC.band_value(n, T, P1, P2, w, int(np.floor(n ** a)), NBLOCKS)
        vals[str(a)] = v
    a_best = max(vals, key=vals.get)
    out = dict(truth=truth, c=c, n=n, T=T, O=O, band=vals[a_best], a_best=float(a_best), band_by_a=vals, gap=O - vals[a_best], seconds=time.time() - t0)
    (R / f"entrada310_{truth}_c{c:g}_n{n}.json").write_text(json.dumps(out, indent=1))
    return out


def main():
    jobs = [(tr, c, n) for tr, c in CELLS for n in NS]
    jobs = [j for j in jobs if not (R / f"entrada310_{j[0]}_c{j[1]:g}_n{j[2]}.json").exists()]
    jobs.sort(key=lambda j: -j[1] * j[2] ** 3)
    print(f"{len(jobs)} jobs, 2 workers", flush=True)
    t0 = time.time()
    with Pool(2, initializer=low_priority) as pool:
        for o in pool.imap_unordered(run_job, jobs):
            print(f"[{time.time() - t0:6.0f}s] {o['truth']:>5} c={o['c']:<4} n={o['n']:5d} O={o['O']:.3f} band={o['band']:.3f} gap={o['gap']:.3f} a={o['a_best']} ({o['seconds']:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
