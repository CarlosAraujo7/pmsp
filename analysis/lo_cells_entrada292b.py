"""
analysis/lo_cells_entrada292b.py (Entrada 292b, seguimento do Ciclo 57)
=======================================================================
Celulas novas do laboratorio LeadingOnes e valores EXATOS delas (results/entrada292b_lo_exact.csv), calculados ANTES de rodar qualquer aprendiz.
  Serie de escala (c = 0,40; n cresce, logo cresce a informacao por execucao): homogeneas H400, H800 e com qualidade oculta q em {0,3; 1; 3}: XN200, X400, X800 (as de n = 100 e 200 sao H40, N200 e X40 da Entrada 292).
  Serie de deslocamento (n = 100, c = 0,40, qualidade CONSTANTE do RLS_2): SQ2 (q = 2) e SQ05 (q = 0,5). O conhecimento offline (acao unica, mistura, cronograma) vem do AJUSTE de H40 (q = 1) e e' TRANSFERIDO.
Para n >= 400 as grades exatas de mistura e de cronograma sao grosseiras (so' o custo): nao se interpretam; os valores exatos usados la' sao aleatorio, bracos fixos e oraculos.
Uso: python -m analysis.lo_cells_entrada292b
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pmsp import lo_exact as E  # noqa: E402

QHET = (0.3, 1.0, 3.0)
CELLS_B = {
    "XN200": dict(n=200, c=0.40, ks=[1, 2], lazy=None, q=QHET, credit=0),
    "X400": dict(n=400, c=0.40, ks=[1, 2], lazy=None, q=QHET, credit=0),
    "X800": dict(n=800, c=0.40, ks=[1, 2], lazy=None, q=QHET, credit=0),
    "H400": dict(n=400, c=0.40, ks=[1, 2], lazy=None, q=(1.0,), credit=0),
    "H800": dict(n=800, c=0.40, ks=[1, 2], lazy=None, q=(1.0,), credit=0),
    "SQ2": dict(n=100, c=0.40, ks=[1, 2], lazy=None, q=(2.0,), credit=0),
    "SQ05": dict(n=100, c=0.40, ks=[1, 2], lazy=None, q=(0.5,), credit=0),
}
XFER = ("SQ2", "SQ05")          # celulas com conhecimento offline transferido de H40: acao 0 (RLS_1), mistura 0,6, cronograma (1, 0, 1900)


def horizon(cell):
    return int(round(cell["c"] * cell["n"] ** 2))


def main():
    out = ROOT / "results" / "entrada292b_lo_exact.csv"
    rows = []
    for name, cell in CELLS_B.items():
        n, T = cell["n"], horizon(cell)
        Ps = [E.tables(n, cell["ks"], lazy=cell["lazy"], q1=q)[0] for q in cell["q"]]
        w = [1.0] * len(Ps)
        small = n >= 400
        L = E.class_ladder(n, T, Ps, w, n_switch=3 if small else 41, mix_grid=2 if small else 21)
        r = dict(cell=name, n=n, T=T, c=cell["c"], credit=cell["credit"], qhet=len(cell["q"]) > 1, coarse=small,
                 fixed0=L["fixed"][0], fixed1=L["fixed"][1], rand=L["random"], mix=L["mixture"][0], mix_q=L["mixture"][1],
                 sched=L["switch_time"][0], sched_a1=L["switch_time"][1][0], sched_a2=L["switch_time"][1][1], sched_s=L["switch_time"][1][2],
                 dyn_class=L["dynamic_class"], dyn_informed=L["dynamic_informed"], xfer_static=np.nan, xfer_mix=np.nan, xfer_sched=np.nan)
        if name in XFER:
            K = 2
            def avg(pol):
                return float(sum(E.value(n, E.forward(n, T, P, pol)) for P in Ps) / len(Ps))
            r["xfer_static"] = avg(E.pol_fixed(K, n, 0))
            r["xfer_mix"] = avg(E.pol_mix(K, n, [0.6, 0.4]))
            r["xfer_sched"] = avg(E.pol_switch_time(K, n, 1, 0, 1900))
        rows.append(r)
        print(name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("escrito", out)


if __name__ == "__main__":
    main()
