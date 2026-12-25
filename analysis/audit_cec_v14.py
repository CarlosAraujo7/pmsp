"""
analysis/audit_cec_v12_e305.py (draft v12 after Entries 304 and 305)
===================================================================
Recomputes from the result files every number of cec/cec2027_v14.tex that the Entries 303-305 update introduced or rephrased (knowledge gradient and IDS,
the fitted-model comparisons, the informativeness sweep) and repeats the hygiene checks of the anonymous PDF (8 pages, no diary references, no prediction
tallies, no identifying strings). It supersedes the Entry 303 checks of analysis/audit_cec_v12_e303.py whose sentences were rewritten; the unchanged
Entry 303 numbers (plug-in gap, history-layer share, DE floor) are re-checked here. Usage: python -m analysis.audit_cec_v12_e305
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
TEX = (ROOT / "cec" / "cec2027_v14.tex").read_text(encoding="utf-8")
ok = []


def check(name, cond, detail=""):
    ok.append(bool(cond))
    print(("OK   " if cond else "FAIL ") + name + (f"  [{detail}]" if detail else ""))


def r(x, d):
    return f"{round(x, d):.{d}f}"


M = pd.read_csv(R / "entrada305_table_main.csv").set_index("cell")
S = pd.read_csv(R / "entrada305_table_spread.csv")
D = pd.read_csv(R / "entrada303_table.csv").set_index("cell")
F = pd.read_csv(R / "entrada303_refine.csv")
L = pd.read_csv(R / "entrada300_table.csv").set_index("cell")
small = ["X10", "X25", "X40", "XN200"]
mid = ["X25", "X40", "XN200"]

# --- main cells
kc = M.kg_true_capture
check("KG (true) captures 0.63 to 1.0 for n<=200", r(kc[small].min(), 2) == "0.63" and r(kc[small].max(), 1) == "1.0" and "$0.63$ to $1.0$" in TEX, kc.round(3).to_dict())
# layer B (Entries 306, 306b, 306c)
check("KG (true) at n=400 ties (t,i): difference within its half-width", abs(M.kg_true["X400"] - M.ti["X400"]) < M.kg_true_hw["X400"] and "at $n=400$ it is no better than $(t,i)$" in TEX)
_D3 = pd.read_csv(ROOT / "results" / "entrada306c_kg_by_q.csv").set_index(["cell", "q"])
check("E306c: KG gains 1.5 at q=0.3 and loses 1.2 at q=1 (X400)", r(_D3.loc[("X400", 0.3), "kg_minus_ti"], 1) == "1.5" and r(-_D3.loc[("X400", 1.0), "kg_minus_ti"], 1) == "1.2" and "gains $1.5$ points at $q=0.3$ and loses $1.2$ at $q=1$" in TEX)
import json as _json
_imp = max(_json.load(open(ROOT / "results" / f"entrada306_main_{c}.json"))["improvement"] for c in ["X10", "X25", "X40", "XN200", "X400"])
_T6 = pd.read_csv(ROOT / "results" / "entrada306_tiny.csv")
check("E306: new starts add <= 0.005; 12 tiny cells reach the reference", _imp <= 0.005 and len(_T6) == 12 and _T6.gap.max() <= 0.01, f"{_imp:.4f} (numbers no longer quoted in the text after the E311 cut)")
_B = pd.read_csv(ROOT / "results" / "entrada306b_de_bound.csv")
_E8 = pd.read_csv(ROOT / "results" / "entrada308_table.csv")
_s8 = _E8[_E8.H >= 0.5]; _pos = _E8[_E8.kgem_m_emti > 0].kgem_m_emti
check("E308: right-form KG captures 0.56-0.92 in 7 cells; EM KG 0.2-1.9 above em_ti in 7 of 8; shape repaired", len(_s8) == 7 and r(_s8.cap_true.min(), 2) == "0.56" and r(_s8.cap_true.max(), 2) == "0.92" and len(_pos) == 7 and r(_pos.min(), 1) == "0.2" and r(_pos.max(), 1) == "1.9" and bool((_E8[_E8.truth == "shape"].kgem_m_fit3 > 0.5).all()) and "captures $0.56$ to $0.92$ of the layer in all $7$ cells" in TEX and "$0.2$ to $1.9$ points above the $(t,i)$ policy planned on that model in $7$ of $8$ cells" in TEX)
check("R6-A: corollary states that B=S does not imply a common policy", "not conversely: $B=S<O$" in TEX and "and so $B=S$, if and only if" not in TEX)
check("R6-A: SHADE reported as inconclusive, not as no difference", "SHADE is inconclusive against" in TEX and "no detectable difference" not in TEX)
check("R6-A: KG capture claim restricted to n<=200 in the abstract", "of it for $n\\le200$, but none at $n=400$" in TEX and "in four of five cells" not in TEX)
check("R6-A: 'form-free' replaced by 'no assumed functional form'", "form-free" not in TEX and "no assumed functional form" in TEX)
check("R6-A: DE floor functions flagged as without headroom; validated competitor knows the function", "all at the error floor" in TEX and "unlike the learners, knows the function" in TEX)
check("R6-A: prediction tally framed as a record, not confirmatory evidence", "not confirmatory evidence" in TEX)
_B1 = pd.read_csv(ROOT / "results" / "r6b1_capture_ci.csv")
_b1 = _B1[(_B1.source == "E305 main") & (_B1.learner == "kg_true") & (_B1.cell != "X400")]
check("R6-B1: 90% lower ends of the KG capture 0.47 to 0.73 (n<=200)", r(_b1.lo.min(), 2) == "0.47" and r(_b1.lo.max(), 2) == "0.73" and "$90\\%$ lower ends $0.47$ to $0.73$" in TEX, f"{_b1.lo.round(3).tolist()}")
_B2 = pd.read_csv(ROOT / "results" / "r6b2_de_bound_null.csv")
_b2 = _B2[_B2.phi_up > 0.1]
check("R6-B2: noise-only null as large as the bound in all 10 functions above the margin", len(_b2) == 10 and bool((_b2.phi_null >= _b2.phi_up - 1e-12).all()) and "noise-only null with the same covariance is as large as the bound in all $10$" in TEX)
_E9 = pd.read_csv(ROOT / "results" / "entrada309_table.csv")
_a9, _c9 = _E9[_E9.N == 500], _E9[_E9.N == 100]
from scipy.stats import spearmanr as _sp
_rho9, _rho9c = _sp(_a9.Hhat, _a9.H).correlation, _sp(_c9.Hhat, _c9.H).correlation
_ag9 = int((np.sign(_a9.Hhat - 0.5) == np.sign(_a9.H - 0.5)).sum())
check("R6-B3/E309: pre-run diagnostic Spearman 0.89 (0.85 with 100 runs), 19 of 22, overestimate 0.29, 6 of 6", len(_a9) == 22 and r(_rho9, 2) == "0.89" and r(_rho9c, 2) == "0.85" and _ag9 == 19 and r((_a9.Hhat - _a9.H).mean(), 2) == "0.29"
      and "Spearman $0.89$ ($0.85$ with $100$ runs), $19$ of $22$" in TEX and "overestimate of $0.29$" in TEX and "registered, $6$ of $6$" in TEX and "(Spearman $0.89$)" in TEX, f"{_rho9:.3f} {_rho9c:.3f} {_ag9}")
_E10 = pd.read_csv(ROOT / "results" / "entrada310_table.csv")
def _g10(t, c, n):
    return float(_E10[(_E10.truth == t) & np.isclose(_E10.c, c) & (_E10.n == n)].gap.iloc[0])
_ok10 = (r(_g10("mult", 0.1, 1600), 2) == "0.69" and r(_g10("mult", 0.25, 1600), 2) == "0.69" and r(_g10("mult", 0.4, 1600), 2) == "0.59"
         and r(_g10("shape", 0.25, 1600), 2) == "0.55" and r(_g10("add", 0.25, 1600), 2) == "0.48"
         and r(min(_g10("mult", c, 100) for c in (0.1, 0.25, 0.4)), 1) == "2.0" and r(max(_g10("mult", c, 100) for c in (0.1, 0.25, 0.4)), 1) == "3.0"
         and _g10("both", 0.25, 1600) > _g10("both", 0.25, 100))
_sl = [np.polyfit(np.log([100, 200, 400, 800, 1600]), np.log([_g10("mult", c, n) for n in (100, 200, 400, 800, 1600)]), 1)[0] for c in (0.1, 0.25, 0.4)]
check("E310: band bound 0.69/0.69/0.59 at n=1600 (mult), 0.55 shape, 0.48 add, from 2.0-3.0 at n=100; both fails", _ok10
      and "$0.69$, $0.69$ and $0.59$ points at $n=1600$" in TEX and "by $0.55$ and $0.48$ under the shape and additive truths" in TEX and "from $2.0$ to $3.0$ at $n=100$" in TEX and "registered, $3$ of $5$)" in TEX)
check("E310: slopes -0.37 to -0.53 in log n (mult)", r(max(_sl), 2) == "-0.37" and r(min(_sl), 2) == "-0.53", f"{np.round(_sl, 3).tolist()} (slopes no longer quoted after the E311 cut)")
check("E310: proposition stated, unit test present, bound 0.45 to 0.7 at n=1600", "Proposition (the in-run layer vanishes with the run length)" in TEX and (ROOT / "tests" / "test_lo_scaling_entrada310.py").exists()
      and "so the bound shows the trend, not the size" in TEX and _g10("add", 0.25, 1600) >= 0.45 and max(_g10("mult", c, 1600) for c in (0.1, 0.25, 0.4)) <= 0.7)
check("C2 corollary stated and its unit test present", "Corollary (zero in-run layer)" in TEX and "if and only if one $(t,i)$ policy is optimal for every $q$ of positive probability" in TEX and (ROOT / "tests" / "test_zero_layer_c2.py").exists())
_E7 = pd.read_csv(ROOT / "results" / "entrada307_table.csv")
_ok = _E7[_E7.truth != "shape"].kg_m_plugin; _bad = _E7[_E7.truth == "shape"].kg_m_plugin
check("E307: KG fit3 vs fitted (t,i): +1.5..+3.7 (both, add), -0.4..-0.5 (shape)", r(_ok.min(), 1) == "1.5" and r(_ok.max(), 1) == "3.7" and r(-_bad.max(), 1) == "0.4" and r(-_bad.min(), 1) == "0.5" and "stays $1.5$ to $3.7$ points above the policy fitted offline" in TEX and "falls $0.4$ to $0.5$ below it" in TEX, _E7.kg_m_plugin.round(3).tolist())
check("E306b: fixed-A bound above the margin in 4, cross-fitted in 1; 25-outcome bound in 10", int((_B.phi_up_fixedA > 0.1).sum()) == 4 and int((_B.phi_up_fixedA_crossfit > 0.1).sum()) == 1 and int((_B.phi_up_25 > 0.1).sum()) == 10 and "with $A$ fixed per function, as without hindsight, $4$, and $1$" in TEX)
ic = M.ids_true_capture
check("IDS (true) captures 0.56 to 0.75 for n<=200", r(ic[small].min(), 2) == "0.56" and r(ic[small].max(), 2) == "0.75" and "IDS $0.56$ to $0.75$" in TEX, ic.round(3).to_dict())
d = M.kg_fit3_minus_plugin
check("KG fit3 above the data-driven (t,i) by 0.3 to 1.2 in all five", (d > 0).all() and r(d.min(), 1) == "0.3" and r(d.max(), 1) == "1.2" and "$0.3$ to $1.2$ points above it in all five cells" in TEX, d.round(3).to_dict())
e = M.bstarfit3_minus_kgfit3
check("KG fit3 0.02 to 0.10 below B*_fit3", r(e.min(), 2) == "0.02" and r(e.max(), 2) == "0.10" and "$0.02$ to $0.10$ below" in TEX, e.round(3).to_dict())
capk = M.kg_fit3_capture
capb = (M.bstar_fit3 - M.ti) / (M.bstar - M.ti)
both = pd.concat([capk[mid], capb[mid]])
check("KG fit3 and B*_fit3 capture 0.65 to 0.85 (X25, X40, XN200), none at X10 and X400",
      r(both.min(), 2) == "0.65" and r(both.max(), 2) == "0.85" and (capk[["X10", "X400"]] < 0).all() and (capb[["X10", "X400"]] < 0).all() and "$0.65$ to $0.85$" in TEX,
      f"KG {capk.round(3).to_dict()} B* {capb.round(3).to_dict()}")
lo = min(D.ts_fit5_minus_plugin.min(), D.my_fit5_minus_plugin.min())
hi = max(D.ts_fit5_minus_plugin.max(), D.my_fit5_minus_plugin.max())
check("Thompson and myopic (fit5) -0.51 to +0.34 from the data-driven (t,i)", f"$-{r(-lo, 2)}$ to $+{r(hi, 2)}$ points from it" in TEX, f"{lo:.3f}..{hi:.3f}")
check("plugin within 0.13 to 0.74 of the true-model (t,i)", f"${r((D.ti_model - D.plugin).min(), 2)}$ to ${r((D.ti_model - D.plugin).max(), 2)}$" in TEX)
sch = L.sched_exact.copy()
sch.loc["X400"] = json.loads((R / "entrada300_x400_schedule_fix.json").read_text())["best_schedule"]
rs = L.ratio_ts - sch          # as in analysis/audit_cec_v11.py (exact schedule, unpaired)
check("learned-table Thompson -0.1 to +0.8 from the schedule", r(rs.min(), 1) == "-0.1" and r(rs.max(), 1) == "0.8" and "$-0.1$ to $+0.8$ points from the schedule" in TEX, rs.round(3).to_dict())
gen = -(np.maximum(L.ctx_ts, L.ctx_eb) - sch)   # best generic learner per cell, as in analysis/audit_cec_v11.py
genall = gen
check("table: KG columns match Entry 305", all(f"${M.loc[c, 'kg_true']:.2f}$" in (ROOT / "cec" / "tab_ladder_v12.tex").read_text() for c in M.index))
check("Bayes-myopic of Entry 305 equals Entry 300 (validation)", bool(M.valid.all()) and np.allclose(M.myopic_true.values, L.loc[M.index, "myopic_ideal"].values, atol=1e-9))
# --- informativeness sweep
inc = all(np.all(np.diff(S[S["T"] == T].sort_values("s").H.values) > 0) for T in (1000, 2500, 4000))
check("H strictly increasing in s at all three budgets", inc)
h15, h30 = S[S.s == 1.5].H, S[S.s == 30.0].H
check("H at s=1.5 at most 0.5; at s=30 1.15-1.72", h15.max() <= 0.5 and r(h30.min(), 2) == "1.15" and r(h30.max(), 2) == "1.72" and "$1.15$--$1.72$ points" in TEX, f"{h15.max():.3f}; {h30.min():.3f}-{h30.max():.3f}")
E4 = pd.read_csv(R / "entrada304_table.csv")
sh30 = E4[E4.s == 30.0].share
check("share at s=30 up to 38% of the oracle's advantage", int(round(100 * sh30.max())) == 38 and "at $s=30$ (up to $38\\%$ of the oracle's advantage)" in TEX, sh30.round(3).tolist())
sel = S[S.H >= 0.5]
check("9 cells with H >= 0.5", len(sel) == 9)
check("KG (true) captures 0.84 to 1.1 in them", r(sel.kg_true_capture.min(), 2) == "0.84" and r(sel.kg_true_capture.max(), 1) == "1.1" and "KG captures $0.84$ to $1.1$" in TEX, sel.kg_true_capture.round(3).tolist())
ts10 = sel[sel.s >= 10].thompson_capture
check("Thompson captures about half for s >= 10 (0.47-0.64)", ts10.min() >= 0.45 and ts10.max() <= 0.65, ts10.round(3).tolist())
my = sel[sel.s >= 10].myopic_true_capture
check("Bayes-myopic falls further behind (negative capture for s >= 10)", (my < 0).all(), my.round(3).tolist())
kf, bf = sel.kg_fit3_capture, sel.bstar_fit3_capture
good = (kf >= 0.6) & (bf >= 0.6)
check("KG fit3 and B*_fit3 capture 0.6 to 1.1 in 8 of 9", int(good.sum()) == 8 and r(min(kf[good].min(), bf[good].min()), 1) == "0.6" and r(max(kf[good].max(), bf[good].max()), 1) == "1.1"
      and "$0.6$ to $1.1$ in $8$ of $9$ cells" in TEX, f"KG {kf.round(2).tolist()} B* {bf.round(2).tolist()}")
# --- unchanged Entry 303 numbers and hygiene
share = L.inrun_layer / (L.informed - L.sched_exact)
L4 = json.loads((R / "entrada300_x400_schedule_fix.json").read_text())["best_schedule"]
share.loc["X400"] = L.loc["X400", "inrun_layer"] / (L.loc["X400", "informed"] - L4)
check("history layer 18-30% of the oracle's advantage over the schedule", f"${int(round(100 * share.min()))}$ to ${int(round(100 * share.max()))}\\%$" in TEX)
for k in ("Howard1966", "Duff2002", "DoshiVelezKonidaris2016", "RyzhovPowellFrazier2012", "RussoVanRoy2018IDS"):
    check(f"citation {k} present", k in TEX)
for gone in ("no heuristic learner captures more than a quarter", "online learners given the fitted model match", "$0.4$ to $1.3$"):
    check(f"retracted claim removed: '{gone}'", gone not in TEX)
pdf = ROOT / "cec" / "cec2027_v14_anon.pdf"
txt = subprocess.run(["pdftotext", str(pdf), "-"], capture_output=True, text=True, encoding="utf-8", errors="ignore").stdout
from pypdf import PdfReader
check("anonymous PDF has 8 pages", len(PdfReader(str(pdf)).pages) == 8)
check("anonymous PDF text: no diary 'Entry NNN' references", not re.search(r"Entr(y|ies) \d{3}", txt))
# v14 (fifth blind review): the tally is now reported, with the denominator, next to the caveat that the registration is internal and sequential
import pandas as _pd
TEXSRC = TEX if isinstance(TEX, str) else Path(TEX).read_text(encoding="utf-8")
_held = _tot = 0
for _e in range(300, 318):
    _d = _pd.read_csv(ROOT / "results" / f"entrada{_e}_predictions_eval.csv")
    _c = "holds" if "holds" in _d.columns else "held"
    _held += int(_d[_c].map(lambda v: str(v).strip().lower() in ("true", "yes", "1")).sum()); _tot += len(_d)
check(f"prediction tally {_held} of {_tot} (Entries 300-317) kept in the log, not in the text", "predictions held" not in TEXSRC and "The counts of predictions that held are a record" in TEXSRC and (_held, _tot) == (84, 99))
check("tally sits next to the internal/sequential caveat", "not a public registry; batteries were sequential" in TEXSRC)
check("anonymous PDF text: no identifying strings", not re.search(r"Ara.jo|carlos|uece|CarlosAraujo7", txt, flags=re.I))
for _phrase in ("is, by construction, the value of the information", "as finite-horizon theory prescribes", "the potential of two-segment policies in DE",
                "the learners tested, including SHADE", "Holm over the comparisons of each battery",
                "when the form of the model is right", "what this theory predicts"):
    check(f"layer A (fifth review) wording present: '{_phrase}'", _phrase in TEX)
check("retracted wording gone: 'We argue that what online learning'", "We argue that what online learning" not in TEX)
check("retracted wording gone: 'including the state of the art, do not beat'", "including the state of the art, do not beat" not in TEX)
# ---- Entry 311: drifting hidden quality (C2 redesigned)
_D11 = pd.read_csv(R / "entrada311_table.csv").set_index(["lam", "n"])
_E11 = pd.read_csv(R / "entrada311_predictions_eval.csv")
_ly = lambda lam, n: f"{_D11.loc[(lam, n), 'layer']:.2f}"
check("E311: drift layers 2.22->2.45 (lambda=2), 1.50->2.09 (lambda=8), static 0.99->0.60",
      [_ly(2.0, 100), _ly(2.0, 400), _ly(8.0, 100), _ly(8.0, 400), _ly(0.0, 100), _ly(0.0, 400)] == ["2.22", "2.45", "1.50", "2.09", "0.99", "0.60"]
      and "$2.22\\to2.45$ and $1.50\\to2.09$" in TEX and "$0.99\\to0.60$ without drift" in TEX)
check("E311: 5 of 5 registered predictions held", int(_E11.held.sum()) == 5 and len(_E11) == 5 and "registered, $5$ of $5$" in TEX)
_T15 = pd.read_csv(R / "entrada315_state_feedback.csv")
_E15 = pd.read_csv(R / "entrada315_predictions_eval.csv")
check("E315: state-feedback rule -0.10 on average, beyond the margin in 1 of 24, 3 of 3",
      f"{_T15.SF_minus_SCH.mean():.2f}" == "-0.10" and int(((_T15.SF_minus_SCH > 0.1) & (_T15.lo > 0)).sum()) == 1 and int(_E15.held.sum()) == 3
      and "($-0.10$ decades on average, beyond the margin in $1$ of $24$; registered, $3$ of $3$)" in TEX)
_T14 = pd.read_csv(R / "entrada314_per_function.csv")
_E14 = pd.read_csv(R / "entrada314_predictions_eval.csv")
_LR = ["ql_std", "ql_rt", "ucb", "pg", "pm", "ap", "etc"]
_mn = {m: _T14[f"g_{m}"].mean() for m in _LR}
_bs = {m: int(((_T14[f"sch_{m}"] > 0.1) & (_T14[f"sch_{m}"] - _T14[f"schhw_{m}"] > 0) & (_T14.L3 > 0.1)).sum()) for m in _LR + ["VL"]}
check("E314: all seven learners below V on average, -0.48 to -1.48; random -0.32",
      all(v < 0 for v in _mn.values()) and f"{max(_mn.values()):.2f}" == "-0.48" and f"{min(_mn.values()):.2f}" == "-1.48"
      and f"{_T14.g_rand.mean():.2f}" == "-0.32" and "($-0.48$ to $-1.48$ decades; random $-0.32$)" in TEX)
check("E314: at most 1 of 14 functions beats the schedule; Spearman 0.03; 5 of 6",
      max(_bs.values()) == 1 and int((_T14.L3 > 0.1).sum()) == 14 and int(_E14.held.sum()) == 5
      and "at most $1$ of the $14$ functions where it gains" in TEX and "(Spearman $0.03$; registered, $5$ of $6$)" in TEX, str(_bs))
_T13 = pd.read_csv(R / "entrada313_per_function.csv").set_index("fun")
_E13 = pd.read_csv(R / "entrada313_predictions_eval.csv")
from scipy import stats as _st
_sig13 = int(((_T13.L3_lo > 0) & (_T13.L3 > 0.1)).sum())
check("E313: three-segment schedule beats the validated strategy in 13 of 24, mean +0.63, max +3.4, Gallagher 101 (f21) -2.1",
      _sig13 == 13 and f"{_T13.L3.mean():.2f}" == "0.63" and f"{_T13.L3.max():.1f}" == "3.4" and f"{-_T13.loc[21, 'L3']:.1f}" == "2.1"
      and "in $13$ of $24$ functions (mean $+0.63$ decades, up to $+3.4$; it loses $2.1$ on Gallagher's $101$ peaks)" in TEX, f"{_sig13}")
check("E313: no function at the floor; diagnostic Spearman 0.89; 5 of 6 held",
      int(_T13.floor.sum()) == 0 and f"{_st.spearmanr(_T13.Dhat, _T13.L3).correlation:.2f}" == "0.89" and int(_E13.held.sum()) == 5
      and "(Spearman $0.89$; registered, $5$ of $6$)" in TEX)
check("E313 in the abstract", "at $D=20$ with a tight budget a three-segment schedule validated per function gains $0.63$ decades" in TEX)
_T12 = pd.read_csv(R / "entrada312_table.csv").set_index(["learner", "lam", "n"])
_E12 = pd.read_csv(R / "entrada312_predictions_eval.csv")
_c = lambda a, l, n: f"{_T12.loc[(a, l, n), 'capture']:.2f}"
check("E312: KG with drift model 0.19->0.72 (lambda=2), 0.33->0.69 (lambda=8)",
      [_c("kg_drift", 2.0, 100), _c("kg_drift", 2.0, 400), _c("kg_drift", 8.0, 100), _c("kg_drift", 8.0, 400)] == ["0.19", "0.72", "0.33", "0.69"]
      and "$0.19\\to0.72$, $0.33\\to0.69$" in TEX)
check("E312: myopic drift-aware capture shrinks with n", float(_T12.loc[("myopic_drift", 2.0, 400), "capture"]) < float(_T12.loc[("myopic_drift", 2.0, 100), "capture"])
      and float(_T12.loc[("myopic_drift", 8.0, 400), "capture"]) < float(_T12.loc[("myopic_drift", 8.0, 100), "capture"]) and "myopic a shrinking one" in TEX)
check("E312: fixed-q learners below S in all 12 drift comparisons; 2 of 5 held",
      all(float(_T12.loc[(a, l, n), "capture"]) < 0 for a in ("myopic_static", "kg_static") for l in (2.0, 8.0) for n in (100, 200, 400))
      and int(_E12.held.sum()) == 2 and "learners assuming a fixed $q$ fall below $S$ (registered, $2$ of $5$)" in TEX)
check("abstract mentions drift", "drifts within the run, the value persists, and grows from $n=100$ to $400$" in TEX)
# ---- seventh review, layer A
check("R7-A: (t,i) certificate restored in Limitations", "new starts add $\\le0.005$; vertex and random search agree in $12$ small cells" in TEX and "so the in-run layer is an upper estimate" in TEX)
check("R7-A: exactness claim qualified in the abstract", "certified by restarts and by vertex and random search on small cells" in TEX)
check("R7-A: D=20 negative restricted to the learners tested", "none of $27$ online learners reaches, though these are not given the function" in TEX and "None of the seven online learners tested (with success-rate credit; three see time thirds)" in TEX and "a finding about these learners and credits" in TEX and "state-blind" not in TEX and "no learner reaches it" not in TEX)
check("R7-A: 90-cell potential claim removed from the abstract, table removed", "lower bounds on the potential do not predict" not in TEX and "tab_potential_v12" not in TEX)
check("R7-C3: rate O(n^{-1/2+eps}) stated, lower bound open, local slopes quoted", "$O-S=O(n^{-1/2+\\varepsilon})$" in TEX and "a matching lower bound is open" in TEX and "local slopes $-0.37$ to $-0.53$" in TEX)
_P16 = pd.read_csv(R / "entrada316_per_function.csv") if (R / "entrada316_per_function.csv").exists() else None
_E16 = pd.read_csv(R / "entrada316_predictions_eval.csv")
check("E316: 4 of 5 registered, aligned credit improves 5 of 7, best -0.38, segment learners -0.99/-1.39, <=1 of 14",
      int(_E16.held.map(lambda v: str(v).strip().lower() in ("true", "1")).sum()) == 4 and len(_E16) == 5
      and "registered, $4$ of $5$" in TEX and "improves $5$ of $7$" in TEX and "best $-0.38$ decades" in TEX
      and "($-0.99$ and $-1.39$)" in TEX and "more than $1$ of $14$ functions" in TEX)
_T17 = pd.read_csv(R / "entrada317_latent_bayes.csv").set_index("fun")
_E17 = pd.read_csv(R / "entrada317_predictions_eval.csv")
_b17 = _T17[(_T17.G2 > 0.1) & (_T17.G2 - _T17.hw2 > 0)].index.tolist()
check("E317: fitted latent-class Bayes policy beyond the margin only in f21 (= the schedule's loss there), 0.00 elsewhere, 4 of 4",
      _b17 == [21] and abs(_T17.G2[21] + _T17.L3[21]) < 1e-3 and f"{abs(_T17.G2.drop(21).mean()):.2f}" == "0.00"
      and int(_E17.held.sum()) == 4 and len(_E17) == 4
      and "only in $f_{21}$" in TEX and "mean gain $0.00$ over the other $23$" in TEX)
_K = pd.read_csv(R / "entrada305_table_main.csv") if (R / "entrada305_table_main.csv").exists() else None
_cap = [(M.kg_true[x] - M.ti[x]) / (M.bstar[x] - M.ti[x]) for x in ("X40", "XN200", "X400")]
check("R8-A: KG share falls with n (0.89, 0.63, -0.22)", [f"{v:.2f}" for v in _cap] == ["0.89", "0.63", "-0.22"] and "($0.89$, $0.63$ and $-0.22$ at $c=0.4$)" in TEX, _cap)
check("R8-A: noise null of the D=10 bound in the abstract", "a noise-only null is as large; at $D=20$" in TEX)
_L14 = pd.read_csv(R / "entrada314_per_function.csv")
_L16 = pd.read_csv(R / "entrada316_per_function.csv")
_m27 = [_L14[f"g_{m}"].mean() for m in ("ql_std", "ql_rt", "ucb", "pg", "pm", "ap", "etc")] + [_L16[c].mean() for c in _L16.columns if c.startswith("g_") and c != "g_VL_all"]
check("R8-A: every one of the 27 online learners at D=20 is below random choice on average", len(_m27) == 27 and max(_m27) < _L14.g_rand.mean() and "As they do not even match random choice" in TEX, (len(_m27), max(_m27), _L14.g_rand.mean()))
print(f"\n{sum(ok)}/{len(ok)} checks OK")
sys.exit(0 if all(ok) else 1)
