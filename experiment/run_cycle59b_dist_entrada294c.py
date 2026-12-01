"""
experiment/run_cycle59b_dist_entrada294c.py (Entrada 294c, Ciclo 59: controle do espaco de acoes)
===================================================================================================
O competidor offline `val_dist` = distribuicao ESTATICA de (F, CR) (pmsp/de_pc_dist.py: o amostrador por individuo de JADE sem adaptacao) com centros na grade de 12 pares, validado por funcao no ajuste. Mesmo desenho da Entrada 294
(instancias 1-5 para o ajuste e 6-15 para o teste, 3 sementes, T = 1000, desempate pelos pontos de verificacao). Estagios:
  dist_tune   os 12 centros por funcao no ajuste (15 execucoes cada)                              -> results/de_pc_dist_tune_entrada294c.csv
  dist_test   o centro escolhido no ajuste, nas instancias de teste                                -> results/de_pc_dist_test_entrada294c.csv   (tag val_dist)
Reaproveita os auxiliares do executor da Entrada 294 (congelado). Uso: python -m experiment.run_cycle59b_dist_entrada294c --stage dist_tune|dist_test [--workers 4]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from experiment import run_cycle59_de_pc_entrada294 as B  # noqa: E402

R = B.R
OUT = {"dist_tune": "de_pc_dist_tune_entrada294c.csv", "dist_test": "de_pc_dist_test_entrada294c.csv"}


def make_ctl(spec):
    from pmsp import de_pc as PC
    from pmsp import de_pc_dist as PD
    if spec[0] == "dist":
        F, CR = PC.PAIRS[int(spec[1])]
        return PD.StaticDist(F, CR)
    raise ValueError(spec)


def do_task(args):
    fun, inst, items = args                      # items: lista de (spec, tag)
    from pmsp import de_pc as PC
    rows = []
    for spec, tag in items:
        for s in range(B.N_SEED):
            sd = B.seed_of(fun, inst, spec, s)
            out = PC.run_pc(fun, inst, make_ctl(spec), sd, T=B.T)
            rows.append(dict(fun=fun, inst=inst, tag=tag, spec=B.spec_name(spec), seed_i=s, err=out["err"], lg=out["lg"], lg250=out["lg250"], lg500=out["lg500"], lg750=out["lg750"]))
    return rows


def run_tasks(tasks, workers, tag):
    import time
    from multiprocessing import Pool
    t0 = time.perf_counter()
    rows = []
    with Pool(workers, initializer=B.low_priority) as pool:
        for k, r in enumerate(pool.imap_unordered(do_task, tasks, chunksize=1)):
            rows += r
            if (k + 1) % 30 == 0:
                print(f"[de294c {tag}] {k + 1}/{len(tasks)} tarefas ({time.perf_counter() - t0:.0f}s)", flush=True)
    return rows


def validated_dist(tune_df, fun):
    """Especificacao ('dist', k) do centro validado da funcao (chave de desempate de B.rank_key; empate: o primeiro)."""
    names = [B.spec_name(("dist", k)) for k in range(B.NPAIR)]
    nm, _ = B.best_of(tune_df, fun, names)
    return tuple(json.loads(nm))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=list(OUT))
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    import pandas as pd
    B.low_priority()
    if a.stage == "dist_tune":
        tasks = [(f, i, [(("dist", k), "dist") for k in range(B.NPAIR)]) for f in B.FUNS for i in B.TUNE_INST]
    else:
        tune = pd.read_csv(R / OUT["dist_tune"])
        tasks = [(f, i, [(validated_dist(tune, f), "val_dist")]) for f in B.FUNS for i in B.TEST_INST]
    rows = run_tasks(tasks, a.workers, a.stage)
    B.write_rows(R / OUT[a.stage], rows)
    print(f"[de294c {a.stage}] concluido: {len(rows)} execucoes", flush=True)


if __name__ == "__main__":
    main()
