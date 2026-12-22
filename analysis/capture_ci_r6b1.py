"""R6-B1 (post hoc, sixth blind review): 90% intervals for the capture ratios of the laboratory.

capture = (L - ti) / H with H = B* - ti. In the laboratory ti and B* are exact (forward
distributions), so the only noise is the simulated learner mean L; the interval of the ratio is
therefore (L +- hw - ti) / H, with hw the 90% half-width of L (no Fieller correction is needed
because the denominator is exact). Sources: E305 main and spread tables (true and fitted models),
E308 table (right-form KG and EM KG). Output: results/r6b1_capture_ci.csv.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
Z90 = 1.6448536269514722
rows = []

m = pd.read_csv(R / "entrada305_table_main.csv")
for _, r in m.iterrows():
    for lr in ("kg_true", "ids_true", "myopic_true", "kg_fit3"):
        L, hw, H = r[lr], r[lr + "_hw"], r["H"]
        rows.append(dict(source="E305 main", cell=r["cell"], learner=lr, H=H, L=L, hw=hw,
                         capture=(L - r["ti"]) / H, lo=(L - hw - r["ti"]) / H, hi=(L + hw - r["ti"]) / H))

s = pd.read_csv(R / "entrada305_table_spread.csv")
for _, r in s.iterrows():
    if r["H"] < 0.5:
        continue
    for lr in ("kg_true", "kg_fit3", "myopic_true"):
        L, hw, H = r[lr], r[lr + "_hw"], r["H"]
        rows.append(dict(source="E305 spread", cell=f"T{int(r['T'])}_s{r['s']}", learner=lr, H=H, L=L, hw=hw,
                         capture=(L - r["ti"]) / H, lo=(L - hw - r["ti"]) / H, hi=(L + hw - r["ti"]) / H))

e = pd.read_csv(R / "entrada308_table.csv")
for _, r in e.iterrows():
    d = np.load(R / f"entrada308_runs_{r['truth']}_{r['cell']}.npz")
    H = r["H"]
    for lr, ref in (("kg_true", "ti"), ("kg_em", "em_ti")):
        x = d[lr]
        L = x.mean(); hw = Z90 * x.std(ddof=1) / np.sqrt(len(x))
        # capture of the in-run layer of the TRUE model; for kg_em also its margin over em_ti
        rows.append(dict(source="E308", cell=f"{r['truth']}_{r['cell']}", learner=lr, H=H, L=L, hw=hw,
                         capture=(L - r["ti"]) / H, lo=(L - hw - r["ti"]) / H, hi=(L + hw - r["ti"]) / H))

out = pd.DataFrame(rows)
out.to_csv(R / "r6b1_capture_ci.csv", index=False)
pd.set_option("display.width", 200)
print(out.round(3).to_string(index=False))
big = out[(out.learner == "kg_true") & (out.H > 0.5)]
print("\nkg_true, H>0.5: width of the 90% interval of the capture:",
      f"{(big.hi - big.lo).min():.2f}-{(big.hi - big.lo).max():.2f}; lower ends {big.lo.min():.2f}-{big.lo.max():.2f}")
