"""
experiment/run_cycle57_lo_entrada292.py (Entrada 292, Ciclo 57)
===============================================================
Executor do laboratorio LeadingOnes (pmsp/lo_host.py, verdade exata em pmsp/lo_exact.py; celulas em analysis/lo_cells_entrada292.py).

Por celula: (1) AJUSTE: cada familia de aprendizes e cada competidor estatico (braco fixo, mistura, cronograma de uma troca) roda NTUNE execucoes por ponto da grade, sementes do fluxo de ajuste, e a
melhor media escolhe o ponto; (2) TESTE: cada metodo roda NTEST execucoes, sementes do fluxo de teste (distinto), com o ponto escolhido. Metodos: rand (controle), fixed0, fixed1 (a estatica validada e'
a de melhor media no ajuste), mix_val, sched_val, oracle_inf, oracle_class, rg (GRG com tau = 1), grg_def (tau = 5 n), grg_tuned, e para cada um de ql_std, ql_rt, ucb, pg, pm, ap, etc, swucb a
versao padrao (_def) e a ajustada (_tuned). Saidas: results/entrada292_lo_<celula>_summary.csv, _tune.csv e entrada292_lo_runs_<celula>.npz (niveis finais por metodo).
Uso: python -m experiment.run_cycle57_lo_entrada292 [--cells H10,H25,...] [--ntune 2000] [--ntest 20000]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from analysis.lo_cells_entrada292 import CELLS, horizon  # noqa: E402
from pmsp import lo_exact as E  # noqa: E402
from pmsp import lo_host as H  # noqa: E402

SEED_TUNE = 1_000_000
SEED_TEST = 5_000_000


def low_priority():
    try:
        import psutil
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except Exception:
        pass


def hpv(*v):
    h = np.zeros(6)
    for i, x in enumerate(v):
        h[i] = float(x)
    return h


def grids(n, T):
    sw = sorted(set(int(x) for x in np.linspace(0, T, 21)))
    return {
        "fixed": [(0,), (1,)],
        "mix": [(round(q, 2),) for q in np.linspace(0, 1, 11)],
        "sched": [(a1, a2, s) for (a1, a2) in [(0, 1), (1, 0)] for s in sw],
        "grg": [(t,) for t in [1, n / 4, n / 2, n, 2 * n, 4 * n, 8 * n, 16 * n]],
        "ql_std": [(a, f) for a in (0.1, 0.3) for f in (0.05, 0.2)],
        "ql_rt": [(a, f) for a in (0.1, 0.3) for f in (0.05, 0.2)],
        "ucb": [(0.3,), (0.7,), (1.4142,)],
        "pg": [(0.03,), (0.1,), (0.3,)],
        "pm": [(a, 0.05) for a in (0.05, 0.15, 0.3)],
        "ap": [(b, 0.3, 0.05) for b in (0.05, 0.1, 0.2)],
        "etc": [(m,) for m in (5, 10, 20, 40)],
        "swucb": [(w, 1.0) for w in (n / 2, n, 2 * n, 4 * n, 8 * n)],
    }


def defaults(n):
    return {
        "grg": (5 * n,), "ql_std": (0.1, 0.05), "ql_rt": (0.1, 0.05), "ucb": (1.4142,), "pg": (0.1,), "pm": (0.3, 0.05),
        "ap": (0.1, 0.3, 0.05), "etc": (20,), "swucb": (2 * n, 1.0),
    }


class Cell:
    def __init__(self, name):
        c = CELLS[name]
        self.name, self.n, self.c, self.credit = name, c["n"], c["c"], c["credit"]
        self.T = horizon(c)
        self.K = len(c["ks"])
        qs = c["q"]
        self.qvals = np.asarray(qs, float)
        self.qprob = np.full(len(qs), 1.0 / len(qs))
        self.Pimp, self.Pnw = E.tables(self.n, c["ks"], lazy=c["lazy"])
        self.Pclass = sum(E.tables(self.n, c["ks"], lazy=c["lazy"], q1=q)[0] for q in qs) / len(qs)

    def run(self, agent, hp, nrep, seed0, credit=None):
        return H.sim_runs(self.n, self.T, self.K, self.Pimp, self.Pnw, self.Pclass, self.qvals, self.qprob,
                          H.NAMES[agent], np.asarray(hp, float), self.credit if credit is None else credit, nrep, seed0)


def agent_of(fam):
    return {"fixed": "fixed", "mix": "mix", "sched": "sched", "grg": "grg"}.get(fam, fam)


def run_cell(name, ntune, ntest, outdir):
    cell = Cell(name)
    n, T = cell.n, cell.T
    G = grids(n, T)
    t0 = time.time()
    tune_rows, best = [], {}
    for fam, pts in G.items():
        top = (-1e18, None)
        for p in pts:
            fin = cell.run(agent_of(fam), hpv(*p), ntune, SEED_TUNE)[0]
            m = float(fin.mean())
            tune_rows.append(dict(cell=name, family=fam, hp=json.dumps([round(float(x), 4) for x in p]), mean=m, n=ntune))
            if m > top[0]:
                top = (m, p)
        best[fam] = top[1]
    print(f"[{name}] ajuste feito em {time.time() - t0:.0f}s", flush=True)
    methods = {"rand": ("rand", hpv()), "fixed0": ("fixed", hpv(0)), "fixed1": ("fixed", hpv(1)),
               "mix_val": ("mix", hpv(*best["mix"])), "sched_val": ("sched", hpv(*best["sched"])),
               "oracle_inf": ("oracle_inf", hpv()), "oracle_class": ("oracle_class", hpv()), "rg": ("grg", hpv(1))}
    dflt = defaults(n)
    for fam in ["grg", "ql_std", "ql_rt", "ucb", "pg", "pm", "ap", "etc", "swucb"]:
        if fam != "grg":
            methods[fam + "_def"] = (fam, hpv(*dflt[fam]))
        else:
            methods["grg_def"] = ("grg", hpv(*dflt[fam]))
        methods[fam + "_tuned"] = (fam, hpv(*best[fam]))
    # a estatica validada = braco fixo de melhor media no ajuste
    fixed_means = {p: m for r in tune_rows for p, m in [(json.loads(r["hp"])[0], r["mean"])] if r["family"] == "fixed"}
    static_arm = int(max(fixed_means, key=fixed_means.get))
    rows, runs = [], {}
    for mname, (agent, hp) in methods.items():
        fin, succ, a1lo, nlo, a1hi, nhi = cell.run(agent, hp, ntest, SEED_TEST)
        runs[mname] = fin.astype(np.float32)
        rows.append(dict(cell=name, method=mname, agent=agent, hp=json.dumps([round(float(x), 4) for x in hp[:4]]), mean=float(fin.mean()), sd=float(fin.std(ddof=1)),
                         se=float(fin.std(ddof=1) / np.sqrt(ntest)), n=ntest, succ=float(succ.mean()),
                         share1_lo=float(a1lo.sum() / max(nlo.sum(), 1.0)), share1_hi=float(a1hi.sum() / max(nhi.sum(), 1.0)),
                         static_arm=static_arm, credit=cell.credit, T=T, ntune=ntune))
    out = Path(outdir)
    with open(out / f"entrada292_lo_{name}_summary.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(out / f"entrada292_lo_{name}_tune.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(tune_rows[0].keys()))
        w.writeheader()
        w.writerows(tune_rows)
    np.savez_compressed(out / f"entrada292_lo_runs_{name}.npz", **runs)
    print(f"[{name}] teste feito em {time.time() - t0:.0f}s (T = {T}, n = {n})", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", default=",".join(CELLS.keys()))
    ap.add_argument("--ntune", type=int, default=2000)
    ap.add_argument("--ntest", type=int, default=20000)
    ap.add_argument("--out", default=str(ROOT / "results"))
    a = ap.parse_args()
    low_priority()
    for name in a.cells.split(","):
        run_cell(name.strip(), a.ntune, a.ntest, a.out)


if __name__ == "__main__":
    main()
