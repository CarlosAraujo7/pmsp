"""
experiment/run_cycle59_de_pc_entrada294.py (Entrada 294, Ciclo 59)
===================================================================
AUDITORIA DO CONTROLE DE PARAMETROS NO DE/BBOB (pmsp/de_pc.py): a escada de politicas offline sobre a grade de 12 pares (F, CR) contra jDE, JADE e SHADE, no mesmo operador (DE/current-to-pbest/1/bin com arquivo),
mesmo desenho das Entradas 289 e 293: instancias 1-5 para o ajuste e 6-15 para o teste, 3 sementes, D = 10, NP = 100, T = 1000 geracoes, desempenho = log10 do erro final (piso 1e-8).
Estagios (cada um so' gera dados):
  grid_tune    os 12 pares estaticos por funcao no ajuste (15 execucoes cada)                                                -> results/de_pc_grid_tune_entrada294.csv
  ladder_tune  por funcao, os 3 melhores pares do ajuste geram 28 candidatos: 9 misturas de dois (pesos 0,25/0,5/0,75), a mistura uniforme dos tres e 18 cronogramas de uma troca (pares ordenados dos tres, troca na
               geracao 250/500/750), 15 execucoes de ajuste por candidato                                                    -> results/de_pc_ladder_tune_entrada294.csv
  learn_tune   por funcao, tres pontos por regra: jDE tau {0,05; 0,1; 0,2} (tau1 = tau2), JADE c {0,05; 0,1; 0,3}, SHADE H {5, 20, 100}  -> results/de_pc_learn_tune_entrada294.csv
  test         por funcao, nas instancias de teste: controle aleatorio sobre a grade (randgrid), controle aleatorio continuo (randc), o par padrao (0,5; 0,9), o par validado (val_single), mix_val e sched_val
               (o melhor candidato do ajuste, aceito so' se superar o par validado no ajuste, senao fica o par), e a regra de cada familia escolhida no ajuste (jde, jade, shade)  -> results/de_pc_test_entrada294.csv
DESEMPATE: duas politicas com a mesma media final no ajuste (por exemplo as duas no piso 1e-8 em funcoes faceis) sao desempatadas pela media de log10 do erro nas geracoes 750, 500 e 250, nessa ordem, e depois pelo indice.
Uso: python -m experiment.run_cycle59_de_pc_entrada294 --stage grid_tune|ladder_tune|learn_tune|test [--workers 4]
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
SEED0 = 94_000_000
FIELDS = ["fun", "inst", "tag", "spec", "seed_i", "err", "lg", "lg250", "lg500", "lg750"]
NPAIR = 12
LEARN_GRIDS = {
    "jde": [0.05, 0.1, 0.2],
    "jade": [0.05, 0.1, 0.3],
    "shade": [5, 20, 100],
}
OUT = {
    "grid_tune": "de_pc_grid_tune_entrada294.csv",
    "ladder_tune": "de_pc_ladder_tune_entrada294.csv",
    "learn_tune": "de_pc_learn_tune_entrada294.csv",
    "test": "de_pc_test_entrada294.csv",
}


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


def make_ctl(spec):
    from pmsp import de_pc as PC
    kind = spec[0]
    if kind == "static":
        F, CR = PC.PAIRS[int(spec[1])]
        return PC.Static(F, CR)
    if kind == "mix":
        return PC.Mix(spec[1])
    if kind == "sched":
        return PC.Sched([tuple(p) for p in spec[1]])
    if kind == "randgrid":
        return PC.RandGrid()
    if kind == "randc":
        return PC.RandCont()
    if kind == "jde":
        return PC.JDE(spec[1], spec[1])
    if kind == "jade":
        return PC.JADE(spec[1])
    if kind == "shade":
        return PC.SHADE(int(spec[1]))
    raise ValueError(spec)


def do_task(args):
    fun, inst, items = args                      # items: lista de (spec, tag)
    from pmsp import de_pc as PC
    rows = []
    for spec, tag in items:
        for s in range(N_SEED):
            sd = seed_of(fun, inst, spec, s)
            out = PC.run_pc(fun, inst, make_ctl(spec), sd, T=T)
            rows.append(dict(fun=fun, inst=inst, tag=tag, spec=spec_name(spec), seed_i=s, err=out["err"], lg=out["lg"], lg250=out["lg250"], lg500=out["lg500"], lg750=out["lg750"]))
    return rows


def ladder_specs(top3):
    """28 candidatos a partir dos tres melhores pares (indices na grade): 9 misturas de dois, a uniforme dos tres e 18 cronogramas."""
    specs = []
    for (i, j) in itertools.combinations(top3, 2):
        for w in (0.25, 0.5, 0.75):
            q = [0.0] * NPAIR
            q[i], q[j] = w, 1.0 - w
            specs.append(("mix", q))
    q = [0.0] * NPAIR
    for i in top3:
        q[i] = 1.0 / 3.0
    specs.append(("mix", q))
    for a, b in itertools.permutations(top3, 2):
        for s in (250, 500, 750):
            specs.append(("sched", [[0, a], [s, b]]))
    return specs


def learner_specs():
    """{familia: [spec, ...]} com a grade de cada familia."""
    return {fam: [(fam, p) for p in pts] for fam, pts in LEARN_GRIDS.items()}


def rank_key(df):
    """Chave de desempate: (media final, media em 750, 500, 250) -- menor e' melhor."""
    return (round(float(df.lg.mean()), 9), round(float(df.lg750.mean()), 9), round(float(df.lg500.mean()), 9), round(float(df.lg250.mean()), 9))


def best_of(tune_df, fun, spec_names):
    """Entre os nomes de especificacao, o de menor chave no ajuste da funcao (empate: o primeiro da lista)."""
    best = (None, None)
    for nm in spec_names:
        sub = tune_df[(tune_df.fun == fun) & (tune_df.spec == nm)]
        key = rank_key(sub)
        if best[1] is None or key < best[1]:
            best = (nm, key)
    return best


def write_rows(path, rows):
    rows.sort(key=lambda r: (r["fun"], r["tag"], r["spec"], r["inst"], r["seed_i"]))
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
            if (k + 1) % 60 == 0:
                print(f"[de294 {tag}] {k + 1}/{len(tasks)} tarefas ({time.perf_counter() - t0:.0f}s)", flush=True)
    return rows


def top_pairs(grid_df, fun, k=3):
    """Os k melhores pares estaticos de uma funcao no ajuste (chave de desempate acima)."""
    scored = []
    for p in range(NPAIR):
        sub = grid_df[(grid_df.fun == fun) & (grid_df.spec == spec_name(("static", p)))]
        scored.append((rank_key(sub), p))
    scored.sort()
    return [p for _, p in scored[:k]]


def validated_specs(grid_df, lad_df, fun):
    """(par validado, mix_val, sched_val) como especificacoes; mix_val e sched_val voltam ao par se nenhum candidato o supera no ajuste."""
    p = top_pairs(grid_df, fun, 1)[0]
    single = ("static", p)
    single_key = rank_key(grid_df[(grid_df.fun == fun) & (grid_df.spec == spec_name(single))])
    names = sorted(lad_df[lad_df.fun == fun].spec.unique())
    out = {}
    for tag, prefix in (("mix_val", '["mix"'), ("sched_val", '["sched"')):
        cands = [n for n in names if n.startswith(prefix)]
        nm, key = best_of(lad_df, fun, cands)
        out[tag] = tuple(json.loads(nm)) if key[0] < single_key[0] else single
    return single, out["mix_val"], out["sched_val"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=list(OUT))
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    import pandas as pd
    low_priority()
    if a.stage == "grid_tune":
        tasks = [(f, i, [(("static", p), "grid") for p in range(NPAIR)]) for f in FUNS for i in TUNE_INST]
    elif a.stage == "ladder_tune":
        grid = pd.read_csv(R / OUT["grid_tune"])
        tasks = [(f, i, [(sp, "ladder") for sp in ladder_specs(top_pairs(grid, f, 3))]) for f in FUNS for i in TUNE_INST]
    elif a.stage == "learn_tune":
        L = learner_specs()
        tasks = [(f, i, [(sp, fam) for fam in L for sp in L[fam]]) for f in FUNS for i in TUNE_INST]
    else:
        from pmsp import de_pc as PC
        grid = pd.read_csv(R / OUT["grid_tune"])
        lad = pd.read_csv(R / OUT["ladder_tune"])
        learn = pd.read_csv(R / OUT["learn_tune"])
        L = learner_specs()
        tasks = []
        for f in FUNS:
            single, mix_v, sched_v = validated_specs(grid, lad, f)
            items = [(("randgrid",), "randgrid"), (("randc",), "randc"), (("static", PC.DEFAULT_PAIR), "default"), (single, "val_single"), (mix_v, "mix_val"), (sched_v, "sched_val")]
            for fam, pts in L.items():
                nm, _ = best_of(learn, f, [spec_name(sp) for sp in pts])
                items.append((tuple(json.loads(nm)), fam))
            for i in TEST_INST:
                tasks.append((f, i, items))
    rows = run_tasks(tasks, a.workers, a.stage)
    write_rows(R / OUT[a.stage], rows)
    print(f"[de294 {a.stage}] concluido: {len(rows)} execucoes", flush=True)


if __name__ == "__main__":
    main()
