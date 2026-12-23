"""Evaluates the registered predictions of Entry 312 (learners under a drifting hidden quality), rules as frozen."""
from pathlib import Path
import hashlib
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
for line in (R / "entrada312_prereg_hashes.txt").read_text().splitlines()[1:]:
    h, f = line.split("  ", 1)
    data = (ROOT / f).read_bytes()
    ok = hashlib.md5(data).hexdigest() == h or hashlib.md5(data.replace(b"\n", b"\r\n")).hexdigest() == h \
        or hashlib.md5(data.replace(b"\r\n", b"\n")).hexdigest() == h
    assert ok, f"hash changed: {f}"

D = pd.DataFrame([r for p in sorted(R.glob("entrada312_n*_lam*.json")) for r in json.loads(p.read_text())])
assert len(D) == 9 * 7, len(D)
D = D.sort_values(["lam", "n", "learner"])
D.to_csv(R / "entrada312_table.csv", index=False)
X = D.set_index(["learner", "lam", "n"])
drift = [(l, n) for l in (2.0, 8.0) for n in (100, 200, 400)]
allc = [(l, n) for l in (0.0, 2.0, 8.0) for n in (100, 200, 400)]
cap = lambda a, l, n: float(X.loc[(a, l, n), "capture"])
hw = lambda a, l, n: float(X.loc[(a, l, n), "capture_hw"])
mean = lambda a, l, n: float(X.loc[(a, l, n), "mean"])

p1 = [cap(a, l, n) + hw(a, l, n) < 0 for a in ("myopic_static", "kg_static") for l, n in drift]
p2 = [cap("myopic_drift", l, n) >= 0.4 for l, n in drift]
p3 = [mean("myopic_drift", l, n) > mean("kg_drift", l, n) for l, n in drift]
p4 = [cap(a, l, n) < 0 for a in ("ctx_ts", "ctx_ts_disc") for l, n in allc]
p5 = [cap("myopic_drift", l, 400) >= cap("myopic_drift", l, 100) - 0.1 for l in (2.0, 8.0)]
E = pd.DataFrame([
    ("P312-1", f"{sum(p1)} of 12", all(p1)),
    ("P312-2", f"{sum(p2)} of 6; captures {[round(cap('myopic_drift', l, n), 2) for l, n in drift]}", sum(p2) >= 5),
    ("P312-3", f"{sum(p3)} of 6", sum(p3) >= 5),
    ("P312-4", f"{sum(p4)} of 18", all(p4)),
    ("P312-5", f"lambda=2 {cap('myopic_drift', 2.0, 100):.2f}->{cap('myopic_drift', 2.0, 400):.2f}; lambda=8 {cap('myopic_drift', 8.0, 100):.2f}->{cap('myopic_drift', 8.0, 400):.2f}", all(p5)),
], columns=["id", "observed", "held"])
E.to_csv(R / "entrada312_predictions_eval.csv", index=False)
P = D.pivot_table(index="learner", columns=["lam", "n"], values="capture").round(2)
pd.set_option("display.width", 220)
print(P.to_string())
print()
print(E.to_string(index=False))
print(f"\nheld {int(E.held.sum())} of {len(E)}")
