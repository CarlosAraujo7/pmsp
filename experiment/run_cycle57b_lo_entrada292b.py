"""
experiment/run_cycle57b_lo_entrada292b.py (Entrada 292b, seguimento do Ciclo 57)
================================================================================
Reaproveita o executor congelado da Entrada 292 (experiment/run_cycle57_lo_entrada292.py) com as celulas de analysis/lo_cells_entrada292b.py:
  * serie de ESCALA (XN200, X400, X800 com qualidade oculta; H400, H800 homogeneas; c = 0,40): a informacao por execucao cresce com n; ajuste e teste menores onde a execucao e' cara
    (n = 400: 500 e 4.000; n = 800: 300 e 2.000; n = 200: 2.000 e 20.000);
  * serie de DESLOCAMENTO (SQ2: q = 2; SQ05: q = 0,5; n = 100, c = 0,40): alem do ajuste dentro da classe (como sempre), avalia o conhecimento offline TRANSFERIDO de H40 (q = 1): a acao unica, a mistura e
    o cronograma validados em H40 e os hiperparametros ajustados em H40 de cada aprendiz (metodos x_*), em results/entrada292b_lo_<celula>_xfer.csv.
Mudanca declarada (pos hoc, so' desta entrada): a grade do UCB de janela inclui a constante de exploracao c em {0,1; 0,3; 1} (na Entrada 292 so' a janela foi ajustada, c = 1).
Uso: python -m experiment.run_cycle57b_lo_entrada292b --cells XN200,X400,... [--ntune N --ntest N]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from analysis import lo_cells_entrada292b as B  # noqa: E402
from analysis.lo_cells_entrada292 import CELLS  # noqa: E402
from experiment import run_cycle57_lo_entrada292 as R  # noqa: E402

CELLS.update(B.CELLS_B)                    # R.Cell e R.run_cell leem este mesmo dicionario
_grids_orig = R.grids


def grids_b(n, T):
    g = _grids_orig(n, T)
    g["swucb"] = [(w, c) for w in (n / 2, n, 2 * n, 4 * n, 8 * n) for c in (0.1, 0.3, 1.0)]
    return g


R.grids = grids_b
SIZES = {"XN200": (2000, 20000), "X400": (500, 4000), "H400": (500, 4000), "X800": (300, 2000), "H800": (300, 2000), "SQ2": (2000, 20000), "SQ05": (2000, 20000)}
FAMILIES = ["grg", "ql_std", "ql_rt", "ucb", "pg", "pm", "ap", "etc", "swucb"]


def transfer(name, ntest, outdir):
    """Conhecimento offline de H40 avaliado na celula deslocada `name`."""
    src = {r["method"]: r for r in csv.DictReader(open(ROOT / "results" / "entrada292_lo_H40_summary.csv", encoding="utf-8"))}
    cell = R.Cell(name)
    meths = {}
    arm = int(src["rand"]["static_arm"])
    meths["x_static"] = ("fixed", R.hpv(arm))
    meths["x_mix"] = ("mix", R.hpv(*json.loads(src["mix_val"]["hp"])[:1]))
    meths["x_sched"] = ("sched", R.hpv(*json.loads(src["sched_val"]["hp"])[:3]))
    for fam in FAMILIES:
        meths[f"x_{fam}_tuned"] = (fam, R.hpv(*json.loads(src[f"{fam}_tuned"]["hp"])))
    rows = []
    for m, (agent, hp) in meths.items():
        fin, succ, a1lo, nlo, a1hi, nhi = cell.run(agent, hp, ntest, R.SEED_TEST)
        rows.append(dict(cell=name, method=m, agent=agent, hp=json.dumps([round(float(x), 4) for x in hp[:4]]), mean=float(fin.mean()), sd=float(fin.std(ddof=1)),
                         se=float(fin.std(ddof=1) / np.sqrt(ntest)), n=ntest, succ=float(succ.mean()),
                         share1_lo=float(a1lo.sum() / max(nlo.sum(), 1.0)), share1_hi=float(a1hi.sum() / max(nhi.sum(), 1.0)), static_arm=arm, credit=cell.credit, T=cell.T, ntune=0))
    with open(Path(outdir) / f"entrada292b_lo_{name}_xfer.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"[{name}] transferencia feita", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", default=",".join(B.CELLS_B.keys()))
    ap.add_argument("--ntune", type=int, default=0)
    ap.add_argument("--ntest", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "results"))
    a = ap.parse_args()
    R.low_priority()
    for name in [c.strip() for c in a.cells.split(",")]:
        nt, ns = SIZES[name]
        R.run_cell(name, a.ntune or nt, a.ntest or ns, a.out)
        if name in B.XFER:
            transfer(name, a.ntest or ns, a.out)


if __name__ == "__main__":
    main()
