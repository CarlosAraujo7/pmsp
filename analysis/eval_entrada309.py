"""Evaluates the registered predictions of Entry 309 (pre-run diagnostic of the in-run layer).
Reads results/entrada309_{cell}_N{N}.json; writes results/entrada309_table.csv and entrada309_predictions_eval.csv.
Rules exactly as frozen in results/entrada309_predictions.csv."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"

# hashes must still match the frozen ones
for line in (R / "entrada309_prereg_hashes.txt").read_text().splitlines()[1:]:
    h, f = line.split("  ", 1)
    assert hashlib.md5((ROOT / f).read_bytes()).hexdigest() == h, f"hash changed: {f}"

rows = [json.loads(p.read_text()) for p in sorted(R.glob("entrada309_*_N*.json"))]
D = pd.DataFrame(rows)[["cell", "truth", "n", "T", "N", "H", "Hhat", "Uhat", "S_em", "B_em", "O_em", "ti", "bstar", "S_em_under_truth", "seconds"]]
D["err"] = D.Hhat - D.H
D.to_csv(R / "entrada309_table.csv", index=False)
a = D[D.N == 500].set_index("cell")
b = D[D.N == 100].set_index("cell")
assert len(a) == 22 and len(b) == 22, (len(a), len(b))
rho_h = spearmanr(a.Hhat, a.H).correlation
rho_u = spearmanr(a.Uhat, a.H).correlation
agree = int((np.sign(a.Hhat - 0.5) == np.sign(a.H - 0.5)).sum())
within = int((a.err.abs() <= 0.5).sum())
ev = [
    ("P309-1", f"Spearman={rho_h:.3f}", rho_h >= 0.70),
    ("P309-2", f"agree={agree}/22", agree >= 18),
    ("P309-3", f"within={within}/22", within >= 16),
    ("P309-4", f"mean err={a.err.mean():+.3f}", a.err.mean() > 0),
    ("P309-5", f"median|err| N100={b.err.abs().median():.3f} N500={a.err.abs().median():.3f}", b.err.abs().median() > a.err.abs().median()),
    ("P309-6", f"rho_H={rho_h:.3f} rho_U={rho_u:.3f}", rho_h > rho_u),
]
E = pd.DataFrame(ev, columns=["id", "observed", "held"])
E.to_csv(R / "entrada309_predictions_eval.csv", index=False)
pd.set_option("display.width", 220)
print(D.sort_values(["N", "cell"]).round(3).to_string(index=False))
print()
print(E.to_string(index=False))
print(f"\nheld: {int(E.held.sum())} of {len(E)}")
print(f"N=100: Spearman={spearmanr(b.Hhat, b.H).correlation:.3f}, agree={int((np.sign(b.Hhat-0.5)==np.sign(b.H-0.5)).sum())}/22, "
      f"within={int(((b.Hhat-b.H).abs()<=0.5).sum())}/22, mean err={(b.Hhat-b.H).mean():+.3f}")
