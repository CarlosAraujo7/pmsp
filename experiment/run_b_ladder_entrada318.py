"""
experiment/run_b_ladder_entrada318.py (Entrada 318, camada B da oitava revisao): escada de memoria V(t), V(i), V(t,i), B*, O nas cinco celulas do laboratorio,
e refinamento dos blocos de tempo de V(t,i) (50 -> 100 -> 200). Tudo exato, sem simulacao. 1 processo. Retomavel (um json por celula).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pmsp import lo_ladder as LL  # noqa: E402

R = ROOT / "results"
CELLS = {"X10": (100, 1000), "X25": (100, 2500), "X40": (100, 4000), "XN200": (200, 16000), "X400": (400, 64000)}
QV, QP, NB = (0.3, 1.0, 3.0), np.full(3, 1 / 3), 50

for cell, (n, T) in CELLS.items():
    f = R / f"entrada318_{cell}.json"
    if f.exists():
        continue
    t0 = time.time()
    e = json.loads((R / f"entrada300_exact_{cell}.json").read_text())
    C, C1 = LL.ctx(n, T, QV, QP, NB), LL.ctx(n, T, QV, QP, 1)
    P1, P2, *_ = C1
    vsw, k = LL.switch_scan(n, T, C, NB)
    p0 = np.zeros((NB, n + 1)); p0[:k] = 1.0
    vt = {s: LL.ascend(n, T, C, p, tie_levels=True)[0] for s, p in (("switch", p0), ("half", np.full((NB, n + 1), 0.5)))}
    vth, th = LL.threshold_scan(n, T, C1)
    lev = np.arange(n + 1)
    my = (P2.mean(axis=0) > P1.mean(axis=0)).astype(float)[None, :]
    vi, pis = {}, {}
    for s, p in (("threshold", (lev < th).astype(float)[None, :]), ("half", np.full((1, n + 1), 0.5)), ("class_myopic", my)):
        vi[s], pis[s], _ = LL.ascend(n, T, C1, p)
    pi_best = pis[max(vi, key=vi.get)]
    print(cell, f"schedule {vsw:.3f} V(t) {vt} threshold {vth:.3f}@{th} V(i) {vi} ({time.time() - t0:.0f}s)", flush=True)
    st = np.load(R / f"entrada300_ti_policy_{cell}.npy")
    v50, p50, it50 = LL.ascend(n, T, C, st)
    C2, C4 = LL.ctx(n, T, QV, QP, 2 * NB), LL.ctx(n, T, QV, QP, 4 * NB)
    v100, p100, _ = LL.ascend(n, T, C2, LL.refine(p50, 2))
    v200, p200, _ = LL.ascend(n, T, C4, LL.refine(p100, 2))
    out = dict(cell=cell, n=n, T=T, one_switch=vsw, one_switch_blocks=k, Vt=max(vt.values()), Vt_by_start=vt, threshold=vth, threshold_level=th,
               Vi=max(vi.values()), Vi_by_start=vi, class_myopic=e["class_myopic"], Vti_stored=e["ti"], Vti50=v50, Vti100=v100, Vti200=v200,
               bstar=e["bstar"], oracle=e["informed"], pi_level=pi_best[0].round(4).tolist(), seconds=time.time() - t0)
    f.write_text(json.dumps(out, indent=1))
    print(cell, f"V(t,i) stored {e['ti']:.3f} 50 {v50:.3f} 100 {v100:.3f} 200 {v200:.3f} B* {e['bstar']:.3f} O {e['informed']:.3f} ({out['seconds']:.0f}s)", flush=True)
