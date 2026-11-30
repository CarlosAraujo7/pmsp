"""
experiment/run_cycle58_de_entrada293.py (Entrada 293, Ciclo 58)
===============================================================
Escada de politicas e aprendizes AJUSTADOS POR FUNCAO no hospedeiro DE/BBOB (pmsp/de_host.py, de_credit.py, de_policies.py), com o mesmo desenho da Entrada 289: instancias 1-5 para o ajuste e 6-15
para o teste, 3 sementes, D = 10, NP = 100, T = 1000 geracoes, 5 estrategias, desempenho = log10 do erro final (piso 1e-8).
Estagios (cada um so' gera dados):
  ladder_tune   por funcao, as 3 melhores estrategias unicas do ajuste da Entrada 289 geram os candidatos: 9 misturas de dois (pesos 0,25/0,5/0,75), a mistura uniforme das tres e 18 cronogramas de uma
                troca (pares ordenados das tres, troca na geracao 250/500/750); 15 execucoes de ajuste por candidato          -> results/de_ladder_tune_entrada293.csv
  ladder_test   mix_val e sched_val = o melhor candidato do ajuste (mistura ou cronograma contra as acoes unicas, que fazem parte das duas classes) rodado nas instancias de teste
                                                                                                                              -> results/de_ladder_test_entrada293.csv
  learn_tune    aprendizes por funcao em grade pequena (credito de cada um abaixo)                                              -> results/de_learn_tune_entrada293.csv
  learn_test    o ponto escolhido no ajuste, nas instancias de teste                                                            -> results/de_learn_test_entrada293.csv
Aprendizes (familia, grade, credito): ql_rt alfa {0,05; 0,1; 0,3} e ucb c {0,3; 0,7; 1,4142}, pg lr {0,03; 0,1; 0,3}, pm alfa {0,05; 0,15; 0,3}, ap beta {0,05; 0,1; 0,2}: credito `success` (o das Entradas 289-290) e, em chaves `<familia>_rel`, o credito praticavel `rel_incumbent`;
grg tau {1, 3, 10, 30, 100} com `success` (sucesso = taxa >= 0,1) e com `rel_incumbent` (sucesso = o incumbente melhorou), swucb W {20, 50, 100, 200} e c {0,1; 1} com os dois creditos.
Uso: python -m experiment.run_cycle58_de_entrada293 --stage ladder_tune|ladder_test|learn_tune|learn_test [--workers 3]
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

R = ROOT / "results"
FUNS = list(range(1, 25))
TUNE_INST, TEST_INST = [1, 2, 3, 4, 5], list(range(6, 16))
N_SEED, T = 3, 1000
SEED0 = 93_000_000
FIELDS = ["fun", "inst", "tag", "spec", "credit", "seed_i", "err", "lg", "u0", "u1", "u2", "u3", "u4"]

GRIDS = {
    "ql_rt": ("success", [0.05, 0.1, 0.3]),
    "ucb": ("success", [0.3, 0.7, 1.4142]),
    "pg": ("success", [0.03, 0.1, 0.3]),
    "pm": ("success", [0.05, 0.15, 0.3]),
    "ap": ("success", [0.05, 0.1, 0.2]),
}
GRG_TAU = [1, 3, 10, 30, 100]
SW_W = [20, 50, 100, 200]
SW_C = [0.1, 1.0]
LEARNER_KEYS = list(GRIDS) + [k + "_rel" for k in GRIDS] + ["grg_success", "grg_rel", "swucb_success", "swucb_rel"]


def low_priority():
    try:
        import psutil
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except Exception:
        pass


def spec_name(spec):
    return json.dumps(spec, separators=(",", ":"))


def seed_of(fun, inst, spec, s):
    h = int(sum(ord(c) * (i + 1) for i, c in enumerate(spec_name(spec)))) % 9_973
    return SEED0 + fun * 1_000_000 + inst * 10_000 + h * 10 + s


def make_policy(spec, seed):
    from pmsp import de_host as DH
    from pmsp import de_policies as DP
    kind = spec[0]
    if kind == "mix":
        return DP.Mix(spec[1], seed + 13)
    if kind == "sched":
        return DP.Sched([tuple(p) for p in spec[1]])
    if kind == "ql_rt":
        return DH.QL(DH.NSTRAT, seed + 7_919, 1, alpha=spec[1])
    if kind == "ucb":
        return DP.UCBc(spec[1], DH.NSTRAT, seed + 7_919)
    if kind == "pg":
        return DH.PG(DH.NSTRAT, seed + 7_919, spec[1])
    if kind == "pm":
        return DH.PM(DH.NSTRAT, seed + 7_919, alpha=spec[1])
    if kind == "ap":
        return DH.AP(DH.NSTRAT, seed + 7_919, beta=spec[1])
    if kind == "grg":
        return DP.GRG(spec[1], DH.NSTRAT, seed + 7_919, thr=spec[2])
    if kind == "swucb":
        return DP.SWUCB(spec[1], spec[2], DH.NSTRAT, seed + 7_919)
    raise ValueError(spec)


def do_task(args):
    fun, inst, items = args          # items: lista de (spec, credit)
    from pmsp import de_policies as DP
    rows = []
    for it in items:
        spec, credit = it[0], it[1]
        tag = it[2] if len(it) > 2 else ""
        for s in range(N_SEED):
            sd = seed_of(fun, inst, spec, s)
            out = DP.run_policy(fun, inst, make_policy(spec, sd), sd, credit=credit, T=T)
            u = out["use"]
            rows.append(dict(fun=fun, inst=inst, tag=tag, spec=spec_name(spec), credit=credit, seed_i=s, err=out["err"], lg=out["lg"], u0=u[0], u1=u[1], u2=u[2], u3=u[3], u4=u[4]))
    return rows


def single_arm_tune():
    """Media do log10 do erro de cada acao unica no ajuste (Entrada 289), por funcao."""
    import pandas as pd
    d = pd.read_csv(R / "de_tune_entrada289.csv")
    return d.groupby(["fun", "method"]).lg.mean().unstack()


def ladder_specs(top3):
    specs = []
    for (i, j) in itertools.combinations(top3, 2):
        for w in (0.25, 0.5, 0.75):
            q = [0.0] * 5
            q[i], q[j] = w, 1.0 - w
            specs.append(("mix", q))
    q = [0.0] * 5
    for i in top3:
        q[i] = 1.0 / 3.0
    specs.append(("mix", q))
    for a, b in itertools.permutations(top3, 2):
        for s in (250, 500, 750):
            specs.append(("sched", [[0, a], [s, b]]))
    return specs


def learner_specs():
    """{chave: [(spec, credito), ...]} com a grade de cada familia."""
    out = {}
    for fam, (credit, pts) in GRIDS.items():
        out[fam] = [((fam, p), credit) for p in pts]
        out[fam + "_rel"] = [((fam, p), "rel_incumbent") for p in pts]
    out["grg_success"] = [(("grg", t, 0.1), "success") for t in GRG_TAU]
    out["grg_rel"] = [(("grg", t, 0.0), "rel_incumbent") for t in GRG_TAU]
    out["swucb_success"] = [(("swucb", w, c), "success") for w in SW_W for c in SW_C]
    out["swucb_rel"] = [(("swucb", w, c), "rel_incumbent") for w in SW_W for c in SW_C]
    return out


def write_rows(path, rows):
    rows.sort(key=lambda r: (r["fun"], r["spec"], r["credit"], r["inst"], r["seed_i"]))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


def run_tasks(tasks, workers, tag):
    t0 = time.perf_counter()
    rows = []
    with Pool(workers, initializer=low_priority) as pool:
        for k, r in enumerate(pool.imap_unordered(do_task, tasks, chunksize=1)):
            rows += r
            if (k + 1) % 120 == 0:
                print(f"[de293 {tag}] {k + 1}/{len(tasks)} tarefas ({time.perf_counter() - t0:.0f}s)", flush=True)
    return rows


def best_of(tune_rows_df, fun, candidates):
    """candidate -> media do lg no ajuste; devolve o de menor media."""
    best = (1e18, None)
    for c in candidates:
        m = tune_rows_df[(tune_rows_df.fun == fun) & (tune_rows_df.spec == c)].lg.mean()
        if m < best[0]:
            best = (m, c)
    return best[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["ladder_tune", "ladder_test", "learn_tune", "learn_test"])
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    import pandas as pd
    low_priority()
    if a.stage == "ladder_tune":
        arm = single_arm_tune()
        tasks = []
        for f in FUNS:
            top3 = [int(m[3:]) for m in arm.loc[f].sort_values().index[:3]]
            for sp in ladder_specs(top3):
                for i in TUNE_INST:
                    tasks.append((f, i, [(sp, "success", "ladder")]))
        write_rows(R / "de_ladder_tune_entrada293.csv", run_tasks(tasks, a.workers, a.stage))
    elif a.stage == "ladder_test":
        tune = pd.read_csv(R / "de_ladder_tune_entrada293.csv")
        arm = single_arm_tune()
        tasks = []
        for f in FUNS:
            names = sorted(tune[tune.fun == f].spec.unique())
            mixes = [n for n in names if n.startswith('["mix"')]
            scheds = [n for n in names if n.startswith('["sched"')]
            best_single = int(arm.loc[f].values.argmin())
            single_mean = float(arm.loc[f].min())
            out = {}
            for tag, cands in (("mix_val", mixes), ("sched_val", scheds)):
                bc = best_of(tune, f, cands)
                bm = float(tune[(tune.fun == f) & (tune.spec == bc)].lg.mean())
                out[tag] = json.loads(bc) if bm < single_mean else ["sched", [[0, best_single]]]
            for tag, sp in out.items():
                sp = tuple(sp) if sp[0] != "mix" else ("mix", sp[1])
                for i in TEST_INST:
                    tasks.append((f, i, [(sp, "success", tag)]))
        rows = run_tasks(tasks, a.workers, a.stage)
        # rotulos mix_val / sched_val ficam recuperaveis pela especificacao; gravamos tambem a tabela de escolhas
        write_rows(R / "de_ladder_test_entrada293.csv", rows)
    elif a.stage == "learn_tune":
        L = learner_specs()
        tasks = [(f, i, [(sp, cr, key) for key in L for (sp, cr) in L[key]]) for f in FUNS for i in TUNE_INST]
        write_rows(R / "de_learn_tune_entrada293.csv", run_tasks(tasks, a.workers, a.stage))
    else:
        tune = pd.read_csv(R / "de_learn_tune_entrada293.csv")
        L = learner_specs()
        tasks = []
        for f in FUNS:
            items = []
            for key, pts in L.items():
                cand = [(spec_name(sp), cr) for sp, cr in pts]
                best = (1e18, None)
                for (nm, cr), (sp, _) in zip(cand, pts):
                    m = tune[(tune.fun == f) & (tune.spec == nm) & (tune.credit == cr)].lg.mean()
                    if m < best[0]:
                        best = (m, (sp, cr, key))
                items.append(best[1])
            for i in TEST_INST:
                tasks.append((f, i, items))
        write_rows(R / "de_learn_test_entrada293.csv", run_tasks(tasks, a.workers, a.stage))
    print(f"[de293 {a.stage}] concluido", flush=True)


if __name__ == "__main__":
    main()
