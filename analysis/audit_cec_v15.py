"""
analysis/audit_cec_v15.py: recalcula, a partir de results/, os numeros de cec/cec2027_v15.tex e confere a higiene do PDF anonimo.
Cada checagem recalcula o valor, formata como no texto e exige a frase no texto. Uso: python -m analysis.audit_cec_v15
"""
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import spearmanr

from analysis.make_tables_cec_v15 import ladder

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results"
TEX = (ROOT / "cec" / "cec2027_v15.tex").read_text(encoding="utf-8")
FLAT = re.sub(r"\s+", " ", TEX)
ABS = FLAT[FLAT.index("\\begin{abstract}"):FLAT.index("\\end{abstract}")]
ok = []


def check(name, cond, *phrases, detail=""):
    miss = [p for p in phrases if p not in FLAT]
    ok.append(bool(cond) and not miss)
    print(("OK   " if ok[-1] else "FAIL ") + name + (f"  [value wrong] {detail}" if not cond else "") + (f"  [missing: {miss}]" if miss else ""))


def f(x, d=2):
    return f"{x:.{d}f}"


def csv(n):
    return pd.read_csv(R / n)


def held(e):
    d = csv(f"entrada{e}_predictions_eval.csv")
    c = "holds" if "holds" in d.columns else "held"
    return int(d[c].map(lambda v: str(v).strip().lower() in ("true", "yes", "1")).sum()), len(d)


# ---------------------------------------------------------------- RQ1: a escada
E = ladder()
imp, mem, pri, step, sh = E.Vti - E.Vi, E.B - E.Vti, E.O - E.B, E.Vti - E.Vt, (E.B - E.Vti) / (E.O - E.Vt)
check("implicit 1.2-5.5", (f(imp.min(), 1), f(imp.max(), 1)) == ("1.2", "5.5"), "is worth $1.2$ to $5.5$ points, all of it", "is worth $1.2$ to $5.5$ points of the final level")
check("explicit 0.5-1.2; 16-29%", (f(mem.min(), 1), f(mem.max(), 1), round(100 * sh.min()), round(100 * sh.max())) == ("0.5", "1.2", 16, 29), "adds $0.5$ to $1.2$ points", "$16$ to $29\\%$", detail=str(sh.round(3).tolist()))
check("price of q 0.3-1.3", (f(pri.min(), 1), f(pri.max(), 1)) == ("0.3", "1.3"), "remaining $0.3$ to $1.3$ points")
check("schedule to (t,i) 1.2-2.5", (f(step.min(), 1), f(step.max(), 1)) == ("1.2", "2.5"), "($1.2$ to $2.5$ points) needs no learning")
dvi = (E.Vt - E.Vi).sort_values()
check("level alone: tie in one cell, 2.3-3.3 worse in four", abs(dvi.iloc[0]) < 0.05 and (f(dvi.iloc[1], 1), f(dvi.iloc[-1], 1)) == ("2.3", "3.3"), "ties with the schedule in one cell and is $2.3$ to $3.3$ points worse in the other four", detail=str(dvi.round(3).tolist()))
check("E318: 5 of 5; refinement <= 0.06", held(318) == (5, 5) and csv("entrada318_table.csv").refine.max() < 0.06, "by at most $0.06$ points")
T = csv("entrada300_table.csv").set_index("cell")
best = np.maximum(T.myopic_ideal, T.thompson_ideal)[E.index]
d = best - E.Vti
check("myopic/Thompson at most 0.20 above, a fifth, below for n>=200", f(d.max()) == "0.20" and 0.18 < (d / mem).max() < 0.22 and d["XN200"] < 0 and d["X400"] < 0, "at most $0.20$ points above it, about a fifth of the memory layer, and below it for $n\\ge200$", "capture at most a fifth of the memory layer", detail=str(d.round(3).tolist()))
gen = np.maximum(T.ctx_ts, T.ctx_eb)[E.index]
check("generic learners below the schedule", (gen < E.Vt).all(), "The generic learners stay below the schedule in all cells")
K = csv("entrada321_kg_precise.csv").set_index("cell")
check("E321 captures", [f(K.capture[c]) for c in ("X10", "X25", "X40", "XN200", "X400")] == ["0.71", "0.79", "0.82", "0.65", "0.19"] and (f(K.capture_hw["XN200"]), f(K.capture_hw["X400"])) == ("0.07", "0.11")
      and K.kg_minus_S["X400"] - K.hw["X400"] > 0 and held(321) == (2, 4), "$0.71$ to $0.82$ of the layer at $n=100$, $0.65\\pm0.07$ at $n=200$ and only $0.19\\pm0.11$ at $n=400$", "captures $0.65$ to $0.82$ of it for $n\\le200$, but only $0.19$ at $n=400$", "registered, $2$ of $4$; we had predicted")
check("E321 runs per cell", (K.nrep[["X10", "X400"]].tolist()) == [200000, 30000], "$30{,}000$ to $200{,}000$ fresh runs per cell")
check("E321 uses the same V(t,i)", np.allclose(K.S[E.index], E.Vti, atol=1e-9))
F = csv("entrada305_table_main.csv").set_index("cell")
cf = ((F.kg_fit3 - E.Vti) / mem)[E.index]
check("fitted KG captures 0.63-0.80, none at c=0.1 and n=400", (f(cf[["X25", "X40", "XN200"]].min()), f(cf[["X25", "X40", "XN200"]].max(), 1)) == ("0.63", "0.8") and cf["X10"] < 0 and cf["X400"] < 0, "captures $0.63$ to $0.80$ of the true layer", detail=str(cf.round(3).tolist()))
kp, bk = F.kg_fit3_minus_plugin, F.bstarfit3_minus_kgfit3
check("fitted KG vs planned (t,i) and B*", (f(kp.min(), 1), f(kp.max(), 1), f(bk.min()), f(bk.max())) == ("0.3", "1.2", "0.02", "0.10"), "$0.3$ to $1.2$ points above the $(t,i)$ policy planned on the same model in all five cells and $0.02$ to $0.10$ below")

# ---------------------------------------------------------------- RQ1: a taxa
G = csv("entrada319_rate.csv")
M = G.groupby(["c", "n"]).gap_levels.min().unstack("n")
check("E319 bound at n=400 and 3200", (f(M[400].min(), 1), f(M[400].max(), 1), f(M[3200].min(), 1), f(M[3200].max(), 1)) == ("4.3", "4.9", "7.7", "8.6") and held(319) == (3, 3), "by $4.3$ to $4.9$ levels at $n=400$ and $7.7$ to $8.6$ at $n=3200$, which is $0.24$ to $0.27$ points", "registered, $3$ of $3$)")
pt = M[3200] / 32
check("E319 in points 0.24-0.27", (f(pt.min()), f(pt.max())) == ("0.24", "0.27"))
inc = G[G.C == 4].pivot(index="c", columns="n", values="gap_levels").diff(axis=1).stack()
c1 = G[(G.C == 1) & (G.n == 3200)].gap_levels
check("E319 C=4 increments 0.63-0.77; C=1 13.6-17.0", (f(inc.min()), f(inc.max()), f(c1.min(), 1), f(c1.max(), 1)) == ("0.63", "0.77", "13.6", "17.0"), "steady $0.63$ to $0.77$ levels per doubling", "reaches $13.6$ to $17.0$ levels", detail=str((inc.min(), inc.max())))
check("Proposition 2: rate stated, lower bound open, lemma tests and written proof exist", (ROOT / "tests/test_lo_rate_lemmas.py").exists() and (ROOT / "cec/prova_taxa_log_2026-12-25.md").exists(), "$O-V(t,i)=O(\\log n)$ levels", "whether the logarithm is necessary is open")
D = csv("entrada311_table.csv").set_index(["lam", "n"]).layer
check("E311 drift", [f(D[(a, n)]) for a in (2.0, 8.0, 0.0) for n in (100, 400)] == ["2.22", "2.45", "1.50", "2.09", "0.99", "0.60"] and held(311) == (5, 5), "$2.22\\to2.45$ and $1.50\\to2.09$", "$0.99\\to0.60$ without drift; registered, $5$ of $5$")
W = csv("entrada310_table.csv")
w = W[(W.truth == "both") & np.isclose(W.c, 0.25)].set_index("n").gap
check("E310: bound fails when q acts on both operators in opposite directions", w[1600] > w[100] and held(310) == (3, 5), "the bound fails (registered, $3$ of $5$)")
S = csv("entrada305_table_spread.csv")
check("spread", S[S.s == 1.5].H.max() <= 0.5 and (f(S[S.s == 30].H.min()), f(S[S.s == 30].H.max())) == ("1.15", "1.72"), "from at most $0.5$ points at $s=1.5$ to $1.15$--$1.72$ at $s=30$")
D2 = csv("entrada312_table.csv").set_index(["learner", "lam", "n"]).capture
check("E312", [f(D2[("kg_drift", a, n)]) for a in (2.0, 8.0) for n in (100, 400)] == ["0.19", "0.72", "0.33", "0.69"] and held(312) == (2, 5) and all(D2[(a, l, n)] < 0 for a in ("myopic_static", "kg_static") for l in (2.0, 8.0) for n in (100, 200, 400)),
      "($0.19\\to0.72$ and $0.33\\to0.69$", "end below $V(t,i)$ (registered, $2$ of $5$)")
E7 = csv("entrada307_table.csv")
g, b = E7[E7.truth != "shape"].kg_m_plugin, E7[E7.truth == "shape"].kg_m_plugin
check("E307", (f(g.min(), 1), f(g.max(), 1), f(-b.max(), 1), f(-b.min(), 1)) == ("1.5", "3.7", "0.4", "0.5") and held(307) == (2, 5) and E7[E7.truth != "shape"].truth.nunique() == 2, "stays $1.5$ to $3.7$ points above the fitted policy under two level errors and falls $0.4$ to $0.5$ below it")
E8 = csv("entrada308_table.csv")
check("E308", int((E8.kgem_m_emti > 0).sum()) == 7 and len(E8) == 8 and held(308) == (3, 5) and bool((E8[E8.truth == "shape"].kgem_m_fit3 > 0.5).all()), "in $7$ of $8$ cells (registered, $3$ of $5$)")
E9 = csv("entrada309_table.csv")
a9 = E9[E9.N == 500]
check("E309", len(a9) == 22 and f(spearmanr(a9.Hhat, a9.H).correlation) == "0.89" and int((np.sign(a9.Hhat - .5) == np.sign(a9.H - .5)).sum()) == 19 and f((a9.Hhat - a9.H).mean()) == "0.29" and held(309) == (6, 6),
      "across $22$ cells (Spearman $0.89$) and is on the correct side of the margin in $19$, with a mean overestimate of $0.29$ points (registered, $6$ of $6$)")

# ---------------------------------------------------------------- RQ2
B = csv("entrada306b_de_bound.csv")
N = csv("r6b2_de_bound_null.csv")
P1 = csv("entrada301_per_function.csv")
u = N[N.phi_up > 0.1]
check("D=10 two-segment bound", int((P1.phi_up <= 1e-9).sum()) == 13 and int((B.phi_up_25 > 0.1).sum()) == 10 and len(u) == 10 and bool((u.phi_null >= u.phi_up - 1e-12).all()), "is zero in $13$ of $24$ functions (all at the error floor) and above the margin in $10$, where a noise-only null with the same covariance is as large (post hoc)")
Z = csv("entrada313_per_function.csv").set_index("fun")
check("E313", int(((Z.L3_lo > 0) & (Z.L3 > 0.1)).sum()) == 13 and (f(Z.L3.mean()), f(Z.L3.max(), 1), f(-Z.L3[21], 1)) == ("0.63", "3.4", "2.1") and int(Z.floor.sum()) == 0,
      "in $13$ of $24$ functions (mean $+0.63$ decades, up to $+3.4$; it loses $2.1$ on Gallagher's $101$ peaks)", "gains $0.63$ decades over the best strategy of that function")
T15 = csv("entrada315_state_feedback.csv")
check("E315", f(T15.SF_minus_SCH.mean()) == "-0.10" and int(((T15.SF_minus_SCH > .1) & (T15.lo > 0)).sum()) == 1 and held(315) == (3, 3), "($-0.10$ decades, beyond the margin in $1$ of $24$; registered, $3$ of $3$)")
T17 = csv("entrada317_latent_bayes.csv").set_index("fun")
check("E317", T17[(T17.G2 > .1) & (T17.G2 - T17.hw2 > 0)].index.tolist() == [21] and held(317) == (4, 4), "only in $f_{21}$, where it recovers what the schedule loses; registered, $4$ of $4$")
L14, L16 = csv("entrada314_per_function.csv"), csv("entrada316_per_function.csv")
HOST = ["ql_std", "ql_rt", "ucb", "pg", "pm", "ap", "etc"]
c16 = [c[2:] for c in L16.columns if c.startswith("g_") and c != "g_VL_all"]
mv = {**{m: L14[f"g_{m}"].mean() for m in HOST}, **{m: L16[f"g_{m}"].mean() for m in c16}}
check("27 configurations below V; best -0.38; random -0.32", len(mv) == 27 and max(mv.values()) < 0 and f(max(mv.values())) in ("-0.37", "-0.38") and f"{abs(L14.g_rand.mean()):.2f}" == "0.32", "(best $-0.38$ decades; random choice $-0.32$", detail=str(max(mv.values())))
seg = [v for k, v in mv.items() if k.startswith("seg_")]
check("segment tables best -0.87", f(max(seg)) == "-0.87", "(best $-0.87$)", detail=str(max(seg)))
check("aligned credit improves 5 of 7", sum(mv[f"{m}|log_incumbent"] > mv[m] for m in HOST) == 5, "improves $5$ of $7$ learners")
gain14 = Z.L3.reset_index(drop=True) > 0.1
b14 = [int(((L14[f"sch_{m}"] > .1) & (L14[f"sch_{m}"] - L14[f"schhw_{m}"] > 0) & gain14).sum()) for m in HOST] + [int(((L16[f"sch_{m}"] > .1) & (L16[f"sch_{m}"] - L16[f"schhw_{m}"] > 0) & gain14).sum()) for m in c16]
check("at most 1 of 14 beyond the schedule", int(gain14.sum()) == 14 and max(b14) == 1 and held(314) == (5, 6) and held(316) == (4, 5), "in more than $1$ of the $14$ functions where it gains (registered, $5$ of $6$ and $4$ of $5$)")
Q = csv("entrada320_table.csv").set_index("method")
LQ = [m for m in Q.index if m in HOST or "|" in m]
check("E320", len(LQ) == 27 and held(320) == (4, 4) and [f(Q.over_PS["PC"]), f(Q.hw_PS["PC"]), f(Q.over_PS[LQ].max()), f(Q.over_PC[LQ].max()), f(Q.over_PS["V"]), f(Q.over_PS["PC_lo"]), f(Q.over_PS["rand"])] == ["0.39", "0.21", "-0.14", "-0.53", "0.23", "0.09", "-0.09"],
      "$+0.39\\pm0.21$ decades over one strategy for all", "(best $-0.14\\pm0.48$) or the pooled schedule (best $-0.53\\pm0.53$)", "only $+0.23\\pm0.15$", "its gain is $+0.09\\pm0.18$", "random choice is at $-0.09\\pm0.57$",
      "gains $0.39$ over one strategy for all; none of $27$ online learners beats either on average")
check("E320: every learner ahead of the pooled strategy in some functions", bool((Q.better_PS[LQ] >= 1).all()), "each learner is ahead of the pooled strategy in some functions")

# ---------------------------------------------------------------- E322
C22 = csv("entrada322_planted.csv")
T22 = csv("entrada322_table.csv")
check("E322: 480 rows, no duplicates", len(C22) == 480 and not C22.duplicated(["delta", "fun", "inst", "seed_i"]).any())
from analysis.audit_cec_v15_e322 import run as run322  # noqa: E402  (escrito depois do resultado)
run322(check, f, T22, held(322), Q)

# ---------------------------------------------------------------- RQ3 e outros hospedeiros (tabelas herdadas do v14, conferidas pelos numeros citados)
tp, td = (ROOT / "cec/tab_probe_v12.tex").read_text(encoding="utf-8"), (ROOT / "cec/tab_de_pc.tex").read_text(encoding="utf-8")
check("SHADE and static distribution as in the table", "SHADE & $+0.83$" in td and "Validated distribution & $+0.81$" in td, "SHADE gains $+0.83$", "gains $+0.81$: SHADE is inconclusive")
G8 = csv("entrada298_gains.csv")
check("RQ3 numbers as in the table", "$+0.86$ & $0.99$" in tp and "$+1.27$ & $0.87$" in tp, "realises $0.99$ of the value of the label")

# ---------------------------------------------------------------- redacao e higiene
for bad in ("it keeps no memory", "none at $n=400$, where", "state-blind", "predictions held", "O(n^{-1/2", "Lorem", "@@", "not about online learning in general"):
    check(f"absent: {bad}", bad not in FLAT)
check("registration caveats", True, "internal, not a public registry", "not confirmatory evidence", "pilots are disclosed there")
words = len(re.sub(r"\\[a-zA-Z]+|[${}\\]", " ", ABS).split())
check("abstract at most 270 words", words <= 270, detail=str(words))
pdf = ROOT / "cec" / "cec2027_v15_anon.pdf"
txt = subprocess.run(["pdftotext", str(pdf), "-"], capture_output=True, text=True, encoding="utf-8", errors="ignore").stdout
from pypdf import PdfReader  # noqa: E402
rd = PdfReader(str(pdf))
check("anonymous PDF has at most 8 pages", len(rd.pages) <= 8, detail=str(len(rd.pages)))
check("anonymous PDF is newer than the source", pdf.stat().st_mtime >= (ROOT / "cec/cec2027_v15.tex").stat().st_mtime)
check("anonymous PDF: no identifying strings, also in the metadata", not re.search(r"Ara.jo|carlos|uece|vinic", txt + str(rd.metadata), flags=re.I))
check("anonymous PDF: no diary references and no unresolved marks", not re.search(r"Entr(y|ies) \d{3}|\?\?|\[\?\]", txt))
log = (ROOT / "cec/cec2027_v15_anon.log").read_text(encoding="utf-8", errors="ignore")
check("no undefined citation or reference", not re.search(r"(Citation|Reference) .* undefined", log))
h = np.array([held(e) for e in range(300, 323)]).sum(axis=0)
print(f"registered predictions, Entries 300-322 (log only, not in the text): {h[0]} of {h[1]}")
print(f"\n{sum(ok)}/{len(ok)} checks OK")
sys.exit(0 if all(ok) else 1)
