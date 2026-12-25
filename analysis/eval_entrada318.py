"""analysis/eval_entrada318.py (Entrada 318): avalia as previsoes registradas da escada de memoria."""
import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
for line in (R / "entrada318_prereg_hashes.txt").read_text().splitlines()[1:]:
    h, f = line.split("  ", 1)
    d = (ROOT / f).read_bytes()
    assert h in {hashlib.md5(x).hexdigest() for x in (d, d.replace(b"\r\n", b"\n"), d.replace(b"\n", b"\r\n"))}, f"hash changed: {f}"
D = pd.DataFrame([json.loads((R / f"entrada318_{c}.json").read_text()) for c in ("X10", "X25", "X40", "XN200", "X400")]).set_index("cell")
D["best_single"] = D[["Vt", "Vi"]].max(axis=1)
D["implicit"] = D.Vti50 - D.Vi                 # valor de acrescentar o tempo ao nivel
D["joint"] = D.Vti50 - D.best_single           # valor de ver tempo E nivel, alem do melhor dos dois
D["memory50"], D["memory200"] = D.bstar - D.Vti50, D.bstar - D.Vti200
D["refine"] = D.Vti200 - D.Vti50
D["free_schedule"] = D.Vt - D.one_switch
D["cost_q"] = D.oracle - D.bstar
cols = ["n", "T", "one_switch", "Vt", "Vi", "Vti50", "Vti200", "bstar", "oracle", "implicit", "joint", "memory50", "memory200", "refine", "free_schedule", "cost_q"]
D[cols].to_csv(R / "entrada318_table.csv")
ev = [
    ("P318-1", f"V(i) < V(t) in {int((D.Vi < D.Vt).sum())} of 5", int((D.Vi < D.Vt).sum()) >= 4),
    ("P318-2", f"implicit identification V(t,i)-V(i) > explicit memory B*-V(t,i) in {int((D.implicit > D.memory50).sum())} of 5 (min {D.implicit.min():.2f})", bool((D.implicit > D.memory50).all())),
    ("P318-3", f"refining 50 to 200 blocks raises V(t,i) by at most {D.refine.max():.3f}", bool(D.refine.max() <= 0.1)),
    ("P318-4", f"layer after refinement > 0.5 in {int((D.memory200 > 0.5).sum())} of 5", int((D.memory200 > 0.5).sum()) >= 4),
    ("P318-5", f"free schedule beats one switch by at most {D.free_schedule.max():.3f}", bool(D.free_schedule.max() <= 0.3)),
]
E = pd.DataFrame(ev, columns=["id", "observed", "held"])
E.to_csv(R / "entrada318_predictions_eval.csv", index=False)
pd.set_option("display.width", 250)
print(D[cols].round(3).T.to_string())
print(E.to_string(index=False))
