"""
experiment/run_cycle60_lo_bayes_entrada295.py (Entrada 295, Ciclo 60)
=====================================================================
Executor da bateria do APRENDIZ COM ESTRUTURA no laboratorio LeadingOnes com qualidade oculta (pmsp/lo_bayes.py; os executores e hospedeiros da Entrada 292 ficam congelados e sao reutilizados).
Estagios (cada um so' gera dados):
  baselines   as celulas NOVAS X10 (c = 0,10) e X60 (c = 0,60) rodam todos os metodos do executor congelado (ajuste de 2.000 e teste de 20.000 execucoes; sementes de teste 5.000.000)  -> results/entrada295_lo_{summary,tune}_<cel>.csv, entrada295_lo_runs_<cel>.npz
  pairing     validacao do pareamento: o RLS_1 fixo e o oraculo informado do simulador novo reproduzem, repeticao a repeticao, os arrays gravados (em X25, X40, XN200, X400, X800; em X1600 so' o RLS_1 fixo)  -> results/entrada295_pairing_check.json
  bayes       Bayes-miope e Thompson (previa ideal) em X10, X25, X40, X60, XN200, X400, X800, X1600; com a previa MAL ESPECIFICADA e com a GRADE FINA (suporte sem os valores verdadeiros) em X40 e X400
              -> results/entrada295_lo_bayes_runs_<cel>.npz e entrada295_lo_bayes_summary.csv. Mesma semente de teste (5.000.000) e mesmo numero de execucoes dos arrays gravados: diferencas PAREADAS.
Uso: python -m experiment.run_cycle60_lo_bayes_entrada295 --stage baselines|pairing|bayes [--workers 4]
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import tempfile
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
R = ROOT / "results"
SEED_TEST = 5_000_000
QHET = (0.3, 1.0, 3.0)
HET_CELLS = ["X10", "X25", "X40", "X60", "XN200", "X400", "X800", "X1600"]
NEW_CELLS = ["X10", "X60"]
ROBUST_CELLS = ["X40", "X400"]


def low_priority():
    try:
        import psutil
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except Exception:
        pass


def cell_spec(name):
    """(n, T) da celula."""
    if name == "X1600":
        return 1600, 1_024_000
    from analysis.lo_cells_entrada292 import CELLS
    from analysis.lo_cells_entrada292b import CELLS_B
    from analysis.lo_cells_entrada295 import CELLS_C
    for d in (CELLS, CELLS_B, CELLS_C):
        if name in d:
            c = d[name]
            return c["n"], int(round(c["c"] * c["n"] ** 2))
    raise KeyError(name)


def stored_path(name):
    return R / (f"entrada295_lo_runs_{name}.npz" if name in NEW_CELLS else f"entrada292_lo_runs_{name}.npz")


def stored_runs(name):
    return dict(np.load(stored_path(name)))


def tables(n):
    from pmsp import lo_exact as E
    Pimp, _ = E.tables(n, [1, 2])
    return np.ascontiguousarray(Pimp[0]), np.ascontiguousarray(Pimp[1])


# ----------------------------------------------------------------------------------------------- baselines
def baseline_task(name):
    from analysis import lo_cells_entrada292 as C292
    from analysis.lo_cells_entrada295 import CELLS_C
    from experiment import run_cycle57_lo_entrada292 as RUN
    C292.CELLS.update(CELLS_C)                       # o dicionario e' o mesmo objeto do executor congelado
    tmp = Path(tempfile.mkdtemp(prefix="lo295_"))
    RUN.run_cell(name, 2000, 20000, tmp)
    for src in tmp.iterdir():
        dst = R / src.name.replace("entrada292_lo_runs_", "entrada295_lo_runs_").replace("entrada292_lo_", "entrada295_lo_")
        if src.name.endswith("_summary.csv"):
            dst = R / f"entrada295_lo_summary_{name}.csv"
        elif src.name.endswith("_tune.csv"):
            dst = R / f"entrada295_lo_tune_{name}.csv"
        shutil.move(str(src), str(dst))
    shutil.rmtree(tmp, ignore_errors=True)
    return name


# ----------------------------------------------------------------------------------------------- pareamento
def pairing_check():
    from pmsp import lo_bayes as LB
    qv, qp = np.asarray(QHET, float), np.full(3, 1.0 / 3.0)
    out = {}
    for name in ["X25", "X40", "XN200", "X400", "X800", "X1600"]:
        n, T = cell_spec(name)
        P1, P2 = tables(n)
        st = stored_runs(name)
        m = min(2000, len(st["rand"]))
        qg, lp = LB.priors("ideal", qv, qp)
        f0 = LB.sim_bayes(n, T, P1, P2, qv, qp, qg, lp, LB.AGENTS["fixed"], 0, 0, m, SEED_TEST)[0]
        row = {"fixed0_equal": bool(np.allclose(f0, st["fixed0"][:m], atol=1e-4, rtol=0)), "nrep_checked": int(m)}
        if "oracle_inf" in st:
            o = LB.sim_bayes(n, T, P1, P2, qv, qp, qg, lp, LB.AGENTS["oracle"], 0, 0, m, SEED_TEST)[0]
            row["oracle_equal"] = bool(np.allclose(o, st["oracle_inf"][:m], atol=1e-4, rtol=0))
        out[name] = row
        print(f"[pairing {name}] {row}", flush=True)
    (R / "entrada295_pairing_check.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    ok = all(all(v for k, v in r.items() if k.endswith("_equal")) for r in out.values())
    if not ok:
        raise SystemExit("PAREAMENTO FALHOU: o simulador novo nao reproduz os arrays gravados")
    return out


# ----------------------------------------------------------------------------------------------- bayes
def bayes_task(args):
    name, agent, prior, nrep = args
    from pmsp import lo_bayes as LB
    n, T = cell_spec(name)
    P1, P2 = tables(n)
    qv, qp = np.asarray(QHET, float), np.full(3, 1.0 / 3.0)
    qg, lp = LB.priors(prior, qv, qp)
    t0 = time.perf_counter()
    fin, a1, succ, ptrue = LB.sim_bayes(n, T, P1, P2, qv, qp, qg, lp, LB.AGENTS[agent], 0, 0, nrep, SEED_TEST)
    return dict(cell=name, agent=agent, prior=prior, nrep=nrep, mean=float(fin.mean()), se=float(fin.std(ddof=1) / np.sqrt(nrep)), a1_share=float(a1.sum() / (nrep * T)), succ=float(succ.mean()),
                ptrue=float(ptrue.mean()), secs=time.perf_counter() - t0), fin.astype(np.float32)


def bayes_tasks():
    tasks = []
    for name in HET_CELLS:
        nrep = len(stored_runs(name)["rand"])
        for agent in ("myopic", "thompson"):
            tasks.append((name, agent, "ideal", nrep))
        if name in ROBUST_CELLS:
            for prior in ("misspec", "fine"):
                for agent in ("myopic", "thompson"):
                    tasks.append((name, agent, prior, nrep))
    cost = {c: cell_spec(c)[1] * 1.0 for c in HET_CELLS}
    tasks.sort(key=lambda t: -cost[t[0]] * t[3] * (10 if t[2] == "fine" else 1))
    return tasks


def run_bayes(workers):
    tasks = bayes_tasks()
    rows, arrays = [], {}
    t0 = time.perf_counter()
    with Pool(workers, initializer=low_priority) as pool:
        for k, (row, fin) in enumerate(pool.imap_unordered(bayes_task, tasks, chunksize=1)):
            rows.append(row)
            arrays.setdefault(row["cell"], {})[f"{row['agent']}_{row['prior']}"] = fin
            print(f"[bayes] {k + 1}/{len(tasks)} {row['cell']} {row['agent']}/{row['prior']}: media {row['mean']:.2f} ({row['secs']:.0f}s; total {time.perf_counter() - t0:.0f}s)", flush=True)
    for name, d in arrays.items():
        np.savez_compressed(R / f"entrada295_lo_bayes_runs_{name}.npz", **d)
    rows.sort(key=lambda r: (HET_CELLS.index(r["cell"]), r["prior"], r["agent"]))
    with open(R / "entrada295_lo_bayes_summary.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["baselines", "pairing", "bayes"])
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    low_priority()
    if a.stage == "baselines":
        with Pool(min(a.workers, len(NEW_CELLS)), initializer=low_priority) as pool:
            for nm in pool.imap_unordered(baseline_task, NEW_CELLS):
                print(f"[baselines] {nm} concluido", flush=True)
    elif a.stage == "pairing":
        pairing_check()
    else:
        run_bayes(a.workers)
    print(f"[lo295 {a.stage}] concluido", flush=True)


if __name__ == "__main__":
    main()
