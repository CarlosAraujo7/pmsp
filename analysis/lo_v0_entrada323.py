"""analysis/lo_v0_entrada323.py: V(vazio), o valor exato da melhor mistura fixa dos dois operadores (grade em p e busca ternaria), nas 5 celulas principais. Saida: results/entrada323_v0.csv."""
from pathlib import Path

import numpy as np
import pandas as pd

from experiment.run_r6b3_prerun_entrada309 import MAIN
from pmsp import lo_misspec as MS
from pmsp import lo_ti as TI

rows = []
for c, (n, T) in MAIN.items():
    P1, P2 = MS.truth_tables(n, "mult")
    tb, bt = MS.tabs_of(P1, P2), TI.block_of(T, 1)

    def f(p):
        return float(TI.value_only(n, T, tb, [1 / 3] * 3, np.full((1, n + 1), p), bt))

    g = np.linspace(0, 1, 11 if n == 400 else 41)
    v = [f(p) for p in g]
    k = int(np.argmax(v))
    lo, hi = g[max(k - 1, 0)], g[min(k + 1, len(g) - 1)]
    for _ in range(10 if n == 400 else 20):
        a, b = lo + (hi - lo) / 3, hi - (hi - lo) / 3
        if f(a) < f(b):
            lo = a
        else:
            hi = b
    m = (lo + hi) / 2
    fm = f(m)
    rows.append(dict(cell=c, n=n, T=T, V0=max(fm, v[k]), p_rls2=m if fm >= v[k] else g[k]))
D = pd.DataFrame(rows)
D.to_csv(Path(__file__).resolve().parents[1] / "results" / "entrada323_v0.csv", index=False)
print(D)
