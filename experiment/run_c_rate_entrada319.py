"""experiment/run_c_rate_entrada319.py (Entrada 319, camada C): O - S em NIVEIS, limite superior exato pela politica de faixas com sonda C n ln n, n = 100..3200. 1 processo."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pmsp import lo_rate as LR  # noqa: E402

R = ROOT / "results"
f = R / "entrada319_rate.csv"
rows = pd.read_csv(f).to_dict("records") if f.exists() else []
done = {(r["c"], r["n"], r["C"]) for r in rows}
for n in (100, 200, 400, 800, 1600, 3200):
    for c in (0.4, 0.25, 0.1):
        T = int(round(c * n * n))
        for C in (1.0, 2.0, 4.0):
            t0 = int(C * n * np.log(n))
            if (c, n, C) in done or t0 >= T // 2:
                continue
            s = time.time()
            O, S = LR.band(n, T, (0.3, 1.0, 3.0), np.full(3, 1 / 3), t0, 400)
            rows.append(dict(c=c, n=n, C=C, T=T, t0=t0, O=O, S=S, gap_levels=(O - S) * n / 100, seconds=time.time() - s))
            pd.DataFrame(rows).to_csv(f, index=False)
            print(rows[-1], flush=True)
