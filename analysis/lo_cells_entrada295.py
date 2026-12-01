"""
analysis/lo_cells_entrada295.py (Entrada 295, Ciclo 60)
=======================================================
Celulas NOVAS do laboratorio LeadingOnes com qualidade oculta, para a curva dose-resposta da INFORMACAO (o horizonte T = c n^2 decide quantas observacoes o aprendiz tem antes do ponto de troca), e os valores EXATOS delas
(results/entrada295_lo_exact.csv), calculados ANTES de rodar qualquer aprendiz. Todas com n = 100, qualidade oculta q em {0,3; 1; 3} (equiprovaveis) no RLS_2, credito alinhado:
  X10   c = 0,10 (T = 1000)      X60   c = 0,60 (T = 6000)
(X25, c = 0,25, e X40, c = 0,40, sao da Entrada 292.)
Uso: python -m analysis.lo_cells_entrada295
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pmsp import lo_exact as E  # noqa: E402

QHET = (0.3, 1.0, 3.0)
CELLS_C = {
    "X10": dict(n=100, c=0.10, ks=[1, 2], lazy=None, q=QHET, credit=0),
    "X60": dict(n=100, c=0.60, ks=[1, 2], lazy=None, q=QHET, credit=0),
}


def horizon(cell):
    return int(round(cell["c"] * cell["n"] ** 2))


def main():
    out = ROOT / "results" / "entrada295_lo_exact.csv"
    rows = []
    for name, cell in CELLS_C.items():
        n, T = cell["n"], horizon(cell)
        Ps = [E.tables(n, cell["ks"], lazy=cell["lazy"], q1=q)[0] for q in cell["q"]]
        w = [1.0] * len(Ps)
        L = E.class_ladder(n, T, Ps, w, n_switch=41, mix_grid=21)
        r = dict(cell=name, n=n, T=T, c=cell["c"], credit=cell["credit"], qhet=True, coarse=False,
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
