"""
analysis/lo_cells_entrada292.py (Entrada 292, Ciclo 57)
=======================================================
Definicao das celulas do laboratorio LeadingOnes e calculo da escada EXATA de cada uma (pmsp/lo_exact.py), gravada em results/entrada292_lo_exact.csv ANTES de qualquer execucao de aprendiz.

Celulas (n = 100, salvo N200). c = T / n^2.
  H10 H25 H40 H60   homogeneas, credito alinhado, c = 0,10 / 0,25 / 0,40 / 0,60   (folga dinamica 0 / pequena / grande / teto)
  P25 P40           homogeneas, credito PROXY (movimento nao-pior), c = 0,25 / 0,40
  X25 X40           qualidade oculta q em {0,3; 1; 3} (equiprovaveis) no braco RLS_2, c = 0,25 / 0,40
  S40               bracos estacionarios: RLS_1 contra RLS_1 preguicoso (age com prob. 0,5), c = 0,40
  N200              n = 200, c = 0,40, homogenea
Uso: python -m analysis.lo_cells_entrada292
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pmsp import lo_exact as E  # noqa: E402

QHET = (0.3, 1.0, 3.0)   # escolhida depois de calcular so' os valores exatos (nenhum aprendiz tinha rodado): folga informada de 4,6 (c = 0,25) e 3,3 (c = 0,40) pontos alem do cronograma de classe
CELLS = {
    "H10": dict(n=100, c=0.10, ks=[1, 2], lazy=None, q=(1.0,), credit=0),
    "H25": dict(n=100, c=0.25, ks=[1, 2], lazy=None, q=(1.0,), credit=0),
    "H40": dict(n=100, c=0.40, ks=[1, 2], lazy=None, q=(1.0,), credit=0),
    "H60": dict(n=100, c=0.60, ks=[1, 2], lazy=None, q=(1.0,), credit=0),
    "P25": dict(n=100, c=0.25, ks=[1, 2], lazy=None, q=(1.0,), credit=1),
    "P40": dict(n=100, c=0.40, ks=[1, 2], lazy=None, q=(1.0,), credit=1),
    "X25": dict(n=100, c=0.25, ks=[1, 2], lazy=None, q=QHET, credit=0),
    "X40": dict(n=100, c=0.40, ks=[1, 2], lazy=None, q=QHET, credit=0),
    "S40": dict(n=100, c=0.40, ks=[1, 1], lazy=[1.0, 0.5], q=(1.0,), credit=0),
    "N200": dict(n=200, c=0.40, ks=[1, 2], lazy=None, q=(1.0,), credit=0),
}


def horizon(cell):
    return int(round(cell["c"] * cell["n"] ** 2))


def tables_for(cell):
    """Lista de tabelas Pimp (uma por qualidade oculta) e pesos."""
    Ps = [E.tables(cell["n"], cell["ks"], lazy=cell["lazy"], q1=q)[0] for q in cell["q"]]
    return Ps, [1.0] * len(Ps)


def main():
    out = ROOT / "results" / "entrada292_lo_exact.csv"
    rows = []
    for name, cell in CELLS.items():
        n, T = cell["n"], horizon(cell)
        Ps, w = tables_for(cell)
        ns = 41 if n <= 100 else 31
        L = E.class_ladder(n, T, Ps, w, n_switch=ns, mix_grid=21)
        r = dict(cell=name, n=n, T=T, c=cell["c"], credit=cell["credit"], qhet=len(cell["q"]) > 1,
                 fixed0=L["fixed"][0], fixed1=L["fixed"][1], rand=L["random"], mix=L["mixture"][0], mix_q=L["mixture"][1],
                 sched=L["switch_time"][0], sched_a1=L["switch_time"][1][0], sched_a2=L["switch_time"][1][1], sched_s=L["switch_time"][1][2],
                 dyn_class=L["dynamic_class"], dyn_informed=L["dynamic_informed"])
        rows.append(r)
        print(name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    with open(out, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    print("escrito", out)


if __name__ == "__main__":
    main()
