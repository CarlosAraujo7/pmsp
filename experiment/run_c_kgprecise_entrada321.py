"""
experiment/run_c_kgprecise_entrada321.py (Entrada 321, camada C): captura do KG (modelo verdadeiro) com precisao, sementes novas (900.000.000+), pos-estratificada em q.
S = melhor V(t,i) da Entrada 318 (maior entre 50, 100 e 200 blocos); B* da Entrada 300; em n = 800, S e' o limite inferior da politica de faixas (Entrada 319).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pmsp import lo_ctx as LC  # noqa: E402
from pmsp import lo_horizon as LH  # noqa: E402
from pmsp import lo_ladder as LL  # noqa: E402
from numba import njit  # noqa: E402

R = ROOT / "results"
Q, W = np.array([0.3, 1.0, 3.0]), np.full(3, 1 / 3)
CELLS = [("X10", 100, 1000, 200000), ("X25", 100, 2500, 200000), ("X40", 100, 4000, 200000), ("XN200", 200, 16000, 60000), ("X400", 400, 64000, 30000), ("X800", 800, 256000, 6000)]


@njit(cache=True)
def qs_of(n, nrep, seed0, Q, W):
    out = np.zeros(nrep)
    for r in range(nrep):
        np.random.seed(seed0 + r)
        out[r] = LC._init(n, Q, W)[0]
    return out


rows = []
for name, n, T, N in CELLS:
    t0 = time.time()
    P1, P2 = LL.arrays(n, (1.0,))
    P1, P2 = P1[0].copy(), P2[0].copy()
    x = LH.sim_horizon(n, T, P1, P2, Q, W, P1, P2, Q, np.log(W), 0, N, 900_000_000)[0]
    q = qs_of(n, N, 900_000_000, Q, W)
    m = sum(w * x[q == z].mean() for z, w in zip(Q, W))
    hw = 1.645 * np.sqrt(sum(w * w * x[q == z].var(ddof=1) / (q == z).sum() for z, w in zip(Q, W)))
    if name == "X800":
        d = pd.read_csv(R / "entrada319_rate.csv")
        d = d[(d.n == 800) & (d.c == 0.4)]
        S, B = float(d.S.max()), np.nan
    else:
        e = json.loads((R / f"entrada318_{name}.json").read_text())
        S, B = max(e["Vti50"], e["Vti100"], e["Vti200"]), e["bstar"]
    rows.append(dict(cell=name, n=n, T=T, nrep=N, kg=m, hw=hw, S=S, bstar=B, kg_minus_S=m - S, capture=(m - S) / (B - S), capture_hw=hw / (B - S), seconds=time.time() - t0))
    print(rows[-1], flush=True)
D = pd.DataFrame(rows).set_index("cell")
D.to_csv(R / "entrada321_kg_precise.csv")
c = D.capture
ev = [
    ("P321-1", f"capture at c=0.4 for n=100, 200, 400: {c['X40']:.2f}, {c['XN200']:.2f}, {c['X400']:.2f}", bool(c["X40"] > c["XN200"] > c["X400"])),
    ("P321-2", f"n=400: KG - S = {D.kg_minus_S['X400']:.3f} +- {D.hw['X400']:.3f}", bool(D.kg_minus_S["X400"] + D.hw["X400"] < 0)),
    ("P321-3", f"n=800: KG - S_lower = {D.kg_minus_S['X800']:.3f} +- {D.hw['X800']:.3f}", bool(D.kg_minus_S["X800"] + D.hw["X800"] < 0)),
    ("P321-4", f"n=100: captures {c['X10']:.2f}, {c['X25']:.2f}, {c['X40']:.2f}", bool(min(c["X10"], c["X25"], c["X40"]) > 0.5)),
]
E = pd.DataFrame(ev, columns=["id", "observed", "held"])
E.to_csv(R / "entrada321_predictions_eval.csv", index=False)
print(D.round(3).to_string()); print(E.to_string(index=False))
