"""Evaluates the registered predictions of Entry 311 (in-run layer with a drifting hidden quality).
Rules exactly as frozen in results/entrada311_predictions.csv. Writes entrada311_table.csv and entrada311_predictions_eval.csv."""
from pathlib import Path
import hashlib
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
for line in (R / "entrada311_prereg_hashes.txt").read_text().splitlines()[1:]:
    h, f = line.split("  ", 1)
    assert hashlib.md5((ROOT / f).read_bytes()).hexdigest() == h, f"hash changed: {f}"

D = pd.DataFrame([json.loads(p.read_text()) for p in sorted(R.glob("entrada311_n*_lam*.json"))])
D = D[["n", "T", "lam", "O", "B", "S", "layer", "O_minus_S", "O_minus_B", "seconds"]].sort_values(["lam", "n"])
assert len(D) == 9, len(D)
D["share"] = D.layer / D.O_minus_S
D.to_csv(R / "entrada311_table.csv", index=False)
L = D.set_index(["lam", "n"])

# static control must reproduce Entries 305/306
ref = {100: (89.633, 88.647), 200: (90.584, 89.757), 400: (91.184, 90.589)}
for n, (b, s) in ref.items():
    assert abs(L.loc[(0.0, n), "B"] - b) < 0.002 and abs(L.loc[(0.0, n), "S"] - s) < 0.01, (n, L.loc[(0.0, n)])


def lay(lam, n):
    return float(L.loc[(lam, n), "layer"])


def ratio(lam, n):
    return float(L.loc[(lam, n), "O_minus_B"] / L.loc[(lam, n), "O_minus_S"])


ev = [
    ("P311-1", f"lambda=2: {lay(2,100):.3f} -> {lay(2,400):.3f}", lay(2, 400) >= 0.9 * lay(2, 100)),
    ("P311-2", f"lambda=8: {lay(8,100):.3f} -> {lay(8,400):.3f}", lay(8, 400) >= 0.9 * lay(8, 100)),
    ("P311-3", f"(O-B)/(O-S): lambda=2 {ratio(2,100):.3f} -> {ratio(2,400):.3f}; lambda=8 {ratio(8,100):.3f} -> {ratio(8,400):.3f}",
     ratio(2, 400) < ratio(2, 100) and ratio(8, 400) < ratio(8, 100)),
    ("P311-4", f"lambda=2 layers {[round(lay(2, n), 3) for n in (100, 200, 400)]}", all(lay(2, n) > 1.0 for n in (100, 200, 400))),
    ("P311-5", f"layer(400, lambda=2) - layer(400, lambda=0) = {lay(2,400) - lay(0,400):.3f}", lay(2, 400) - lay(0, 400) >= 1.0),
]
E = pd.DataFrame(ev, columns=["id", "observed", "held"])
E.to_csv(R / "entrada311_predictions_eval.csv", index=False)
pd.set_option("display.width", 200)
print(D.round(3).to_string(index=False))
print()
print(E.to_string(index=False))
print(f"\nheld {int(E.held.sum())} of {len(E)}")
