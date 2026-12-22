"""
experiment/run_r6b3_prerun_entrada309.py (Entrada 309, camada B3 do plano da sexta revisao cega)
===============================================================================================
Diagnostico PRE-EXECUCAO da camada do historico: antes de construir um aprendiz, estimar so' com as
execucoes de afinacao quanto o aprendizado dentro da execucao pode render.

Para cada celula e numero de execucoes de afinacao N (100, 500):
  1. N execucoes de exploracao (RLS_1/RLS_2 ao acaso, pmsp/lo_lab2.sim_explore_runs_full, sementes de afinacao);
  2. modelo de classes latentes sem forma assumida ajustado por EM (pmsp/lo_lab2.em_fit, K = 3, 5 faixas, como na Entrada 308);
  3. NO MODELO AJUSTADO: S_em = melhor politica (t, i) (subida de gradiente, 50 blocos, 300 iteracoes, dois pontos iniciais,
     como na Entrada 308), B_em = politica Bayes-otima exata (pmsp/lo_misspec.bayes_optimal_value_tables, G = 30),
     O_em = oraculo do modelo; diagnostico Hhat = B_em - S_em (camada prevista) e Uhat = O_em - S_em (EVPI do modelo, cota superior);
  4. comparacao com a camada VERDADEIRA H = B* - (t, i) ja calculada exatamente nas Entradas 304-307 (nada e' re-simulado).
Nenhum aprendiz e' simulado: o diagnostico usa so' as execucoes de afinacao.

Celulas (22): verdade multiplicativa em 4 celulas principais (E305: X10, X25, X40, XN200; X400 fora por custo); verdade multiplicativa com
espalhamento q em {1/s, 1, s}, n = 100, T em {1000, 2500, 4000}, s em {1.5, 3, 10, 30} (E304/E305: 12 celulas);
verdades both, shape, add em X25 e X40 (E307: 6 celulas).
Execucao com no maximo 2 workers, prioridade BelowNormal.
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
MAIN = {"X10": (100, 1000), "X25": (100, 2500), "X40": (100, 4000), "XN200": (200, 16000), "X400": (400, 64000)}
NS = (100, 500)
NBLOCKS, ITERS, K_EM, NBINS, G = 50, 300, 3, 5, 30
SEED_TUNE = 300_000_000
SEED_PILOT = 7_000_000


def low_priority():
    try:
        import psutil
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except Exception:
        pass


def cells():
    out = []
    for c, (n, T) in MAIN.items():
        if c == "X400":
            continue  # B* no modelo ajustado em n = 400 custa ~3 h por ajuste (Entradas 302-306): fora por custo, decidido antes de rodar
        out.append(dict(name=f"mult_{c}", truth="mult", n=n, T=T, qv=(0.3, 1.0, 3.0)))
    for T in (1000, 2500, 4000):
        for s in (1.5, 3.0, 10.0, 30.0):
            out.append(dict(name=f"spread_T{T}_s{s:g}", truth="mult", n=100, T=T, qv=(1.0 / s, 1.0, s), s=s))
    for tr in ("both", "shape", "add"):
        for c in ("X25", "X40"):
            n, T = MAIN[c]
            out.append(dict(name=f"{tr}_{c}", truth=tr, n=n, T=T, qv=(0.3, 1.0, 3.0), cell=c))
    return out


def true_layer(cell):
    import pandas as pd
    if cell["name"].startswith("mult_"):
        M = pd.read_csv(R / "entrada305_table_main.csv").set_index("cell")
        c = cell["name"][5:]
        return float(M.loc[c, "bstar"]), float(M.loc[c, "ti"])
    if cell["name"].startswith("spread_"):
        S = pd.read_csv(R / "entrada304_table.csv")
        r = S[(S["T"] == cell["T"]) & (np.isclose(S["s"], cell["s"]))]
        assert len(r) == 1, cell
        return float(r["bstar"].iloc[0]), float(r["ti"].iloc[0])
    d = json.loads((R / f"entrada307_{cell['truth']}_{cell['cell']}.json").read_text())
    return float(d["bstar"]), float(d["ti"])


def run_job(job):
    low_priority()
    cell, N, seed, tag = job
    from pmsp import lo_lab2 as L2
    from pmsp import lo_misspec as MS
    from pmsp import lo_ti as TI
    n, T = cell["n"], cell["T"]
    qp = np.full(3, 1 / 3)
    t0 = time.time()
    P1q, P2q = MS.truth_tables(n, cell["truth"], tuple(cell["qv"]))
    a1, s1, a2, s2 = L2.sim_explore_runs_full(n, T, P1q, P2q, qp, N, seed)
    fit = L2.em_fit(a1, s1, a2, s2, n, K=K_EM, nbins=NBINS)
    w = fit["w"]
    M1, M2 = np.ascontiguousarray(fit["M1"]), np.ascontiguousarray(fit["M2"])
    tabs_em = [(np.ascontiguousarray(M1[z]), np.ascontiguousarray(M2[z])) for z in range(K_EM)]
    P1e, P2e = (w[:, None] * M1).sum(0), (w[:, None] * M2).sum(0)
    best = None
    for p0 in (np.repeat((P2e > P1e).astype(float)[None, :], NBLOCKS, axis=0), np.zeros((NBLOCKS, n + 1))):
        Jhat, pib, _ = TI.ascend(n, T, tabs_em, w, p0, NBLOCKS, iters=ITERS)
        if best is None or Jhat > best[0]:
            best = (Jhat, pib)
    S_em = float(best[0])
    B_em = float(MS.bayes_optimal_value_tables(n, T, M1, M2, w, G=G))
    O_em = float(MS.oracle_value(n, T, M1, M2, w))
    out = dict(cell=cell["name"], truth=cell["truth"], n=n, T=T, N=N, seed=seed, tag=tag, em_w=w.tolist(),
               S_em=S_em, B_em=B_em, O_em=O_em, Hhat=B_em - S_em, Uhat=O_em - S_em, seconds=time.time() - t0)
    if tag == "main":
        bstar, ti = true_layer(cell)
        out.update(bstar=bstar, ti=ti, H=bstar - ti,
                   S_em_under_truth=float(TI.value_only(n, T, MS.tabs_of(P1q, P2q), qp, best[1], TI.block_of(T, NBLOCKS))))
        (R / f"entrada309_{cell['name']}_N{N}.json").write_text(json.dumps(out, indent=1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true", help="2 celulas, N = 500, sementes de piloto (7,000,000+)")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    C = cells()
    if a.pilot:
        pick = [c for c in C if c["name"] in ("mult_X25", "spread_T1000_s1.5", "mult_XN200")]
        jobs = [(c, 500, SEED_PILOT, "pilot") for c in pick]
    else:
        jobs = [(c, N, SEED_TUNE, "main") for c in C for N in NS]
        jobs = [j for j in jobs if not (R / f"entrada309_{j[0]['name']}_N{j[1]}.json").exists()]
        # heavy cells first so that the two workers finish together
        jobs.sort(key=lambda j: -j[0]["n"] ** 2 * j[0]["T"])
    print(f"{len(jobs)} jobs, {min(a.workers, 2)} workers", flush=True)
    t0 = time.time()
    with Pool(min(a.workers, 2), initializer=low_priority) as pool:
        for o in pool.imap_unordered(run_job, jobs):
            extra = f" H={o['H']:.3f}" if "H" in o else ""
            print(f"[{time.time() - t0:7.0f}s] {o['cell']:>20} N={o['N']:4d} Hhat={o['Hhat']:.3f} Uhat={o['Uhat']:.3f}{extra} ({o['seconds']:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
