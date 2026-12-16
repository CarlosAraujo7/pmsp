"""
analysis/audit_cec_v12_e303.py (draft v12, after the fourth blind review and Entry 303)
======================================================================================
Recomputes from the result files every NEW number of cec/cec2027_v12.tex (Entry 303, the history-layer share, the error floor of the DE bound) and checks the hygiene fixes of the review (no diary references
and no prediction tallies in the anonymous PDF text). The inherited numbers are covered by analysis/audit_cec_v11*.py. Usage: python -m analysis.audit_cec_v12_e303
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results"
TEX = (ROOT / "cec" / "cec2027_v12.tex").read_text(encoding="utf-8")
ok = []


def check(name, cond, detail=""):
    ok.append(bool(cond))
    print(("OK   " if cond else "FAIL ") + name + (f"  [{detail}]" if detail else ""))


def r(x, d):
    return f"{round(x, d):.{d}f}"


D = pd.read_csv(R / "entrada303_table.csv").set_index("cell")
F = pd.read_csv(R / "entrada303_refine.csv")
L = pd.read_csv(R / "entrada300_table.csv").set_index("cell")

sh = D.share_prior_ts5.dropna()
check("share of the gap recovered 88-113%", f"${int(round(100 * sh.min()))}$ to ${int(round(100 * sh.max()))}\\%$" in TEX, f"{sh.min():.3f}-{sh.max():.3f}")
check("Thompson fit5 minus plugin -0.51..+0.13", f"$-{r(-D.ts_fit5_minus_plugin.min(), 2)}$ to $+{r(D.ts_fit5_minus_plugin.max(), 2)}$" in TEX)
check("Bayes-myopic fit5 minus plugin -0.33..+0.34", f"$-{r(-D.my_fit5_minus_plugin.min(), 2)}$ to $+{r(D.my_fit5_minus_plugin.max(), 2)}$" in TEX)
check("B*_fit3 above plugin 0.4..1.3 in all five", D.bstar_fit3_minus_plugin.min() > 0 and f"$0.4$ to $1.3$ points above" in TEX and r(D.bstar_fit3_minus_plugin.min(), 1) == "0.4" and r(D.bstar_fit3_minus_plugin.max(), 1) == "1.3")
cap = (D.bstar_fit3 - D.ti_model) / (D.bstar_exact - D.ti_model)
mid = cap.loc[["X25", "X40", "XN200"]]
check("capture of the in-run layer 0.68..0.85 (X25, X40, XN200), none in X10 and X400", f"${r(mid.min(), 2)}$ to ${r(mid.max(), 2)}$" in TEX and cap.loc["X10"] < 0 and cap.loc["X400"] < 0, cap.round(3).to_dict())
check("grid rounding at n=400 costs 0.43", f"${r(-D.loc['X400', 'bstar_sim_minus_exact'], 2)}$ points" in TEX)
check("refinement adds at most 0.06", f"at most ${r(F.gain.max(), 2)}$" in TEX, f"{F.gain.max():.4f}")
check("plugin within 0.13 to 0.74 of the true-model (t,i)", f"${r((D.ti_model - D.plugin).min(), 2)}$ to ${r((D.ti_model - D.plugin).max(), 2)}$" in TEX)
share = L.inrun_layer / (L.informed - L.sched_exact)
L4 = json.loads((R / "entrada300_x400_schedule_fix.json").read_text())["best_schedule"]
share.loc["X400"] = L.loc["X400", "inrun_layer"] / (L.loc["X400", "informed"] - L4)
check("history layer 18-30% of the oracle's advantage over the schedule", f"${int(round(100 * share.min()))}$ to ${int(round(100 * share.max()))}\\%$" in TEX, share.round(3).to_dict())
B = pd.read_csv(R / "entrada301_per_function.csv")
col = "phi_up" if "phi_up" in B.columns else None
if col:
    z = B[B[col].abs() < 1e-12]
    check("DE upper bound zero in 13 functions, all at the floor", len(z) == 13 and (z["V"] <= -8 + 1e-9).all() if "V" in z.columns else len(z) == 13, f"{len(z)} zeros")
else:
    check("DE per-function file has phi_up", False, ",".join(B.columns))
for k in ("Howard1966", "Duff2002", "DoshiVelezKonidaris2016"):
    check(f"citation {k} present", k in TEX)
txt = subprocess.run(["pdftotext", str(ROOT / "cec" / "cec2027_v12_anon.pdf"), "-"], capture_output=True, text=True, encoding="utf-8", errors="ignore").stdout
check("anonymous PDF text: no diary 'Entry NNN' references", not re.search(r"Entr(y|ies) \d{3}", txt))
check("anonymous PDF text: no prediction tallies", not re.search(r"\d+\s+of\s+\d+\s+predictions", txt, flags=re.I))
check("anonymous PDF text: no identifying strings", not re.search(r"Ara.jo|carlos|uece|CarlosAraujo7", txt, flags=re.I))
print(f"\n{sum(ok)}/{len(ok)} checks OK")
sys.exit(0 if all(ok) else 1)
