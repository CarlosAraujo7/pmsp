"""Evaluates the registered predictions of Entry 310 (scaling of the in-run layer with n).
Rules exactly as frozen in results/entrada310_predictions.csv. Writes entrada310_table.csv and entrada310_predictions_eval.csv."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
for line in (R / "entrada310_prereg_hashes.txt").read_text().splitlines()[1:]:
    h, f = line.split("  ", 1)
    assert hashlib.md5((ROOT / f).read_bytes()).hexdigest() == h, f"hash changed: {f}"

D = pd.DataFrame([json.loads(p.read_text()) for p in sorted(R.glob("entrada310_*_c*_n*.json"))])
D = D[["truth", "c", "n", "T", "O", "band", "gap", "a_best", "seconds"]].sort_values(["truth", "c", "n"])
assert len(D) == 30, len(D)
D.to_csv(R / "entrada310_table.csv", index=False)
NS = [100, 200, 400, 800, 1600]


def g(truth, c):
    s = D[(D.truth == truth) & np.isclose(D.c, c)].set_index("n").gap
    return s.loc[NS]


def slope(s):
    return float(np.polyfit(np.log(NS), np.log(s.values), 1)[0])


m1, m25, m4 = g("mult", 0.1), g("mult", 0.25), g("mult", 0.4)
dec = lambda s: bool((np.diff(s.values) < 0).all())
sl1, sl25 = slope(m1), slope(m25)
mis = {t: g(t, 0.25) for t in ("shape", "both", "add")}
p4 = all(s.loc[1600] < s.loc[100] and s.loc[1600] < s.loc[400] for s in mis.values())
last = [m1.loc[1600], m25.loc[1600], m4.loc[1600]] + [s.loc[1600] for s in mis.values()]
ev = [
    ("P310-1", f"mult c=0.1 {m1.round(3).tolist()}; c=0.25 {m25.round(3).tolist()}", dec(m1) and dec(m25)),
    ("P310-2", f"gap(1600): c=0.1 {m1.loc[1600]:.3f}, c=0.25 {m25.loc[1600]:.3f}", m1.loc[1600] < 0.75 and m25.loc[1600] < 0.75),
    ("P310-3", f"slopes c=0.1 {sl1:.3f}, c=0.25 {sl25:.3f}", -0.75 <= sl1 <= -0.35 and -0.75 <= sl25 <= -0.35),
    ("P310-4", "; ".join(f"{t} {s.round(3).tolist()}" for t, s in mis.items()), p4),
    ("P310-5", f"gap(1600) < 0.5 in {sum(x < 0.5 for x in last)} of 6: {np.round(last, 3).tolist()}", sum(x < 0.5 for x in last) >= 3),
]
E = pd.DataFrame(ev, columns=["id", "observed", "held"])
E.to_csv(R / "entrada310_predictions_eval.csv", index=False)
pd.set_option("display.width", 220)
print(D.round(3).to_string(index=False))
print()
print(E.to_string(index=False))
print(f"\nheld {int(E.held.sum())} of {len(E)}; slope c=0.4 (pilot cell): {slope(m4):.3f}; "
      + "; ".join(f"slope {t} {slope(s):.3f}" for t, s in mis.items()))
