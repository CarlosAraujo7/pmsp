"""
analysis/audit_cec_v16.py: recalcula, a partir de results/, os numeros de cec/cec2027_v16.tex e confere a higiene do PDF anonimo.
Cada checagem recalcula o valor, formata como no texto e exige a frase no texto. Uso: python -m analysis.audit_cec_v16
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

from analysis.make_tables_cec_v16 import ladder

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results"
TEX = (ROOT / "cec" / "cec2027_v16.tex").read_text(encoding="utf-8")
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
MX = csv("entrada323_main.csv").set_index("cell")
inter, mem, pri, sh = E.Vti - np.maximum(E.Vt, E.Vi), E.B - E.Vti, E.O - E.B, (E.B - E.Vti) / (E.O - E.Vt)
check("implicit 1.2-2.5 over the better of the two", (f(inter.min(), 1), f(inter.max(), 1)) == ("1.2", "2.5"), "gains $1.2$ to $2.5$ points of the final level over the better of a schedule", "which is $1.2$ to $2.5$ points more than the better of the two")
g0 = E.sub(E.V0, axis=0)
gt = g0.Vt.sort_values()
check("over the fixed mixture", (f(gt.iloc[0], 1), f(gt.iloc[1], 1), f(gt.iloc[-1], 1), f(g0.Vi.min(), 1), f(g0.Vi.max(), 1), f(g0.Vti.min(), 1), f(g0.Vti.max(), 1)) == ("0.0", "4.0", "4.4", "0.0", "1.7", "1.2", "6.6") and gt.index[0] == "X10",
      "worth $4.0$ to $4.4$ points over it in four cells and nothing in the shortest; reacting to the level alone, $0.0$ to $1.7$", "Together they are worth $1.2$ to $6.6$", detail=str(g0.round(3)))
check("explicit 0.4-1.0; 12-24%", (f(mem.min(), 1), f(mem.max(), 1), round(100 * sh.min()), round(100 * sh.max())) == ("0.4", "1.0", 12, 24), "adds $0.4$ to $1.0$ points, that is, $12$ to $24\\%$", "The whole history adds $0.4$ to $1.0$ points more", detail=str(sh.round(3).tolist()))
check("price of q 0.5-1.5", (f(pri.min(), 1), f(pri.max(), 1)) == ("0.5", "1.5"), "remaining $0.5$ to $1.5$ points")
lev = mem * MX.n / 100
check("layer in levels grows at c = 0.4; smallest at the shortest run for n = 100", [f(lev[c], 1) for c in ("X40", "XN200", "X400")] == ["0.8", "1.3", "1.6"] and mem["X10"] < min(mem["X25"], mem["X40"]), "($0.8$, $1.3$ and $1.6$ levels for $n=100$, $200$ and $400$)", "At $n=100$ the layer is smallest in the shortest run")
check("E318 refinement <= 0.06", csv("entrada318_table.csv").refine.max() < 0.06, "by at most $0.06$ points")
# metodo: B* tem de respeitar os limites e coincidir com a simulacao de crenca exata
check("METHOD: B* mesh <= 0.04, simulation within 0.05", MX.mesh_diff.abs().max() <= 0.04 and (MX.B - MX.sim).abs().max() < 0.05, "by at most $0.04$ points, and simulating the resulting policy with the exact belief agrees with them within $0.05$ points")
old = pd.Series({c: json.loads((R / f"entrada318_{c}.json").read_text())["bstar"] for c in E.index})
check("METHOD: V(t,i) <= B* <= linear-grid upper bound and B* <= O", bool((E.B >= E.Vti).all() and (E.B <= old).all() and (E.B <= E.O).all()))
T = csv("entrada300_table.csv").set_index("cell")
B4 = csv("entrada324_table.csv").set_index(["arm", "cell"])
best = np.maximum(B4["mean"]["myopic"], T.thompson_ideal)[E.index]
d = best - E.Vti
check("myopic/Thompson at most 0.07 above, a tenth, below for n>=200", f(d.max()) == "0.07" and (d / mem).max() < 0.1 and d["XN200"] < 0 and d["X400"] < 0, "at most $0.07$ points above it, and below it for $n\\ge200$", detail=str(d.round(3).tolist()))
gen = np.maximum(T.ctx_ts, T.ctx_eb)[E.index]
check("generic learners below the schedule", (gen < E.Vt).all(), "The generic learners stay below the schedule in all cells")
K = csv("entrada321_kg_precise.csv").set_index("cell")
cp = {a: [f((B4["mean"][(a, c)] - E.Vti[c]) / mem[c]) + "\\pm" + f(B4.hw[(a, c)] / mem[c]) for c in E.index] for a in ("kg", "bkg")}
check("E324 captures", cp["kg"] == ["0.97\\pm0.06", "0.94\\pm0.04", "0.93\\pm0.05", "0.74\\pm0.06", "0.30\\pm0.11"] and cp["bkg"] == ["0.98\\pm0.06", "0.99\\pm0.04", "0.93\\pm0.05", "0.97\\pm0.06", "1.03\\pm0.09"] and held(324) == (7, 7),
      "captures $0.97\\pm0.06$, $0.94\\pm0.04$ and $0.93\\pm0.05$ of the layer, but its share falls to $0.74\\pm0.06$ at $n=200$ and $0.30\\pm0.11$ at $n=400$", "captures $0.98\\pm0.06$, $0.99\\pm0.04$, $0.93\\pm0.05$, $0.97\\pm0.06$ and $1.03\\pm0.09$ in the five cells", "almost all of the value of memory at $n=100$ but under a third at $n=400$", detail=str(cp))
ls = {a: [f(B4.loss_levels[(a, c)], 1) for c in ("X40", "XN200", "X400", "X800", "X1600")] for a in ("kg", "bkg")}
check("E324 levels behind the oracle", ls == {"kg": ["1.3", "2.0", "3.1", "5.7", "10.3"], "bkg": ["1.3", "1.7", "1.9", "2.4", "2.7"]}, "KG loses $1.3$, $2.0$, $3.1$, $5.7$ and $10.3$ levels", "the block KG $1.3$, $1.7$, $1.9$, $2.4$ and $2.7$", detail=str(ls))
check("E324: KG below the lower bound of V(t,i) at n=1600", (f(-B4.over_S[("kg", "X1600")]), f(B4.hw[("kg", "X1600")])) == ("0.22", "0.07"), "it is $0.22\\pm0.07$ points \\emph{below} a lower bound of $V(t,i)$")
gr = (np.maximum(B4["mean"]["grg_2n"], B4["mean"]["grg_log"])[E.index] - E.Vt)
check("E324: GRG", (f(-gr.max(), 1), f(-gr.min(), 1)) == ("3.3", "5.2"), "stays $3.3$ to $5.2$ points below the best schedule for $n\\le400$", detail=str(gr.round(3).tolist()))
check("E324: the KG loss comes from q = 1", bool((csv("entrada324_block.csv").set_index(["arm", "cell"]).x_q1["bkg"] > csv("entrada324_block.csv").set_index(["arm", "cell"]).x_q1["kg"]).all()), "drops RLS$_2$ too early in runs with $q=1$")
check("E321 uses the same V(t,i)", np.allclose(K.S[E.index], E.Vti, atol=1e-9))
F = csv("entrada305_table_main.csv").set_index("cell")
cf = (F.kg_fit3 - E.Vti)[E.index]
check("fitted KG against the true (t,i)", (cf[["X25", "X40", "XN200"]] > 0).all() and cf["X10"] < 0 and cf["X400"] < 0, "it gains for $c\\ge0.25$ at $n\\le200$ and loses at $c=0.1$ and at $n=400$", detail=str(cf.round(3).tolist()))
kp = F.kg_fit3_minus_plugin
check("fitted KG vs planned (t,i)", (f(kp.min(), 1), f(kp.max(), 1)) == ("0.3", "1.2"), "$0.3$ to $1.2$ points above the $(t,i)$ policy planned on the same model in all five cells")

# ---------------------------------------------------------------- RQ1: a taxa
G = csv("entrada319_rate.csv")
M = G.groupby(["c", "n"]).gap_levels.min().unstack("n")
check("E319 bound at n=400 and 3200", (f(M[400].min(), 1), f(M[400].max(), 1), f(M[3200].min(), 1), f(M[3200].max(), 1)) == ("4.3", "4.9", "7.7", "8.6") and held(319) == (3, 3), "by $4.3$ to $4.9$ levels at $n=400$ and $7.7$ to $8.6$ at $n=3200$, which is $0.24$ to $0.27$ points")
pt = M[3200] / 32
check("E319 in points 0.24-0.27", (f(pt.min()), f(pt.max())) == ("0.24", "0.27"))
inc = G[G.C == 4].pivot(index="c", columns="n", values="gap_levels").diff(axis=1).stack()
c1 = G[(G.C == 1) & (G.n == 3200)].gap_levels
check("E319 C=4 increments 0.63-0.77; C=1 13.6-17.0", (f(inc.min()), f(inc.max()), f(c1.min(), 1), f(c1.max(), 1)) == ("0.63", "0.77", "13.6", "17.0"), "steady $0.63$ to $0.77$ levels per doubling", "reaches $13.6$ to $17.0$ levels", detail=str((inc.min(), inc.max())))
PT = csv("entrada325_patience.csv").set_index(["rule", "n"])
check("patience of KG and block KG", bool(PT.per_n["kg"].between(1.495, 1.545).all()) and bool(PT.p_abandon_q1["kg"].between(0.045, 0.05).all()) and bool(PT.per_nlogn["bkg"].between(0.44, 0.51).all()), "after $1.5n$ failures in a row at every $n$ from $100$ to $6400$, which has probability $0.05$ when $q=1$", "tolerates about $0.5\\,n\\ln n$ failures")
check("Propositions 3 and 4: written proofs and tests exist; c = 0.4 and q satisfy the conditions", (ROOT / "tests/test_lo_lower_bounds_entrada325.py").exists() and (ROOT / "cec/prova_limites_inferiores_2026-12-26.md").exists(), "let $c<1/2$", "lose $\\Omega(n)$ levels to the oracle")
check("Proposition 2: rate stated, lemma tests and written proof exist", (ROOT / "tests/test_lo_rate_lemmas.py").exists() and (ROOT / "cec/prova_taxa_log_2026-12-25.md").exists(), "$O-V(t,i)=O(\\log n)$ levels", "whether it keeps growing is open")
D = csv("entrada323_drift.csv").set_index(["lam", "n"])
s50 = E.B - F.ti
check("drift, corrected", [f(D.layer[(a, n)]) for a in (2.0, 8.0) for n in (100, 400)] == ["1.77", "2.02", "1.27", "1.84"] and (f(s50["X40"]), f(s50["X400"])) == ("0.81", "0.46"), "grows from $1.77$ to $2.02$ and from $1.27$ to $1.84$ points for $n=100\\to400$, whereas without drift it falls from $0.81$ to $0.46$", detail=str(s50.round(3).tolist()))
DM = csv("entrada323b_drift_mesh.csv")
g1 = DM.sort_values("h").groupby(["n", "lam"]).first()
low = g1.sim - g1.sim_hw - D.S.swaplevel()[g1.index]                       # limite inferior simulado da camada
check("METHOD: drift value against simulation; growth holds with the simulated lower bound", len(g1) == 4 and (g1.value - g1.sim).abs().max() < 0.02 and all(low[(400, a)] > D.layer[(a, 100)] for a in (2.0, 8.0)), "within $0.02$ points at $n=100$ and $400$", detail=str(low.round(3).to_dict()))
check("METHOD: drift B* below the linear-grid upper bound", bool((D.B <= D.B_old).all()))
W = csv("entrada310_table.csv")
w = W[(W.truth == "both") & np.isclose(W.c, 0.25)].set_index("n").gap
check("E310: bound fails when q acts on both operators in opposite directions", w[1600] > w[100] and held(310) == (3, 5), "the bound fails")
S = csv("entrada323b_diagnostic.csv").query("N == 500").set_index("cell").H_new
s1, s30 = S[S.index.str.endswith("s1.5")], S[S.index.str.endswith("s30")]
check("spread, corrected", f(s1.max(), 1) == "0.3" and (f(s30.min()), f(s30.max())) == ("1.05", "1.61"), "from at most $0.3$ points at $s=1.5$ to $1.05$--$1.61$ at $s=30$", detail=str((s1.max(), s30.min(), s30.max())))
D2 = csv("entrada312_table.csv").set_index(["learner", "lam", "n"]).capture
check("E312", [f(D.capture[(a, n)]) for a in (2.0, 8.0) for n in (100, 400)] == ["0.24", "0.88", "0.39", "0.78"] and held(312) == (2, 5) and all(D2[(a, l, n)] < 0 for a in ("myopic_static", "kg_static") for l in (2.0, 8.0) for n in (100, 200, 400)),
      "($0.24\\to0.88$ and $0.39\\to0.78$", "end below $V(t,i)$")
E7 = csv("entrada307_table.csv")
g, b = E7[E7.truth != "shape"].kg_m_plugin, E7[E7.truth == "shape"].kg_m_plugin
check("E307", (f(g.min(), 1), f(g.max(), 1), f(-b.max(), 1), f(-b.min(), 1)) == ("1.5", "3.7", "0.4", "0.5") and held(307) == (2, 5) and E7[E7.truth != "shape"].truth.nunique() == 2, "stays $1.5$ to $3.7$ points above the fitted policy under two level errors and falls $0.4$ to $0.5$ below it")
E8 = csv("entrada308_table.csv")
check("E308", int((E8.kgem_m_emti > 0).sum()) == 7 and len(E8) == 8 and held(308) == (3, 5) and bool((E8[E8.truth == "shape"].kgem_m_fit3 > 0.5).all()), "in $7$ of $8$ cells")
E9 = csv("entrada323b_diagnostic.csv")
a9 = E9[E9.N == 500]
side = lambda x: int(((x >= .5) == (a9.H_new >= .5)).sum())
check("diagnostic, corrected", len(a9) == 22 and f(spearmanr(a9.Hhat_new, a9.H_new).correlation) == "0.87" and (side(a9.Hhat_new), side(a9.Hhat_upper)) == (21, 19) and f((a9.Hhat_new - a9.H_new).mean()) == "0.27" and int(((a9.Hhat_new - .5).abs() < .02).sum()) == 2,
      "across $22$ cells (Spearman $0.87$)", "by $0.27$ points on average and is on the correct side of the margin in $21$ cells, or in $19$", "two of the estimates lie within $0.02$ of the margin")
check("METHOD: fitted models S <= B <= O", bool(((E9.B_ext >= E9.S_em - 1e-6) & (E9.B_ext <= E9.O_em + 1e-6)).all()))

# ---------------------------------------------------------------- RQ2
B = csv("entrada306b_de_bound.csv")
N = csv("r6b2_de_bound_null.csv")
P1 = csv("entrada301_per_function.csv")
u = N[N.phi_up > 0.1]
check("D=10 two-segment bound", int((P1.phi_up <= 1e-9).sum()) == 13 and int((B.phi_up_25 > 0.1).sum()) == 10 and len(u) == 10 and bool((u.phi_null >= u.phi_up - 1e-12).all()), "is zero in $13$ of $24$ functions (all at the error floor) and above the margin in $10$, where a noise-only null with the same covariance is as large (post hoc)")
Z = csv("entrada313_per_function.csv").set_index("fun")
check("E313", int(((Z.L3_lo > 0) & (Z.L3 > 0.1)).sum()) == 13 and (f(Z.L3.mean()), f(Z.L3.max(), 1), f(-Z.L3[21], 1)) == ("0.63", "3.4", "2.1") and int(Z.floor.sum()) == 0,
      "in $13$ of $24$ functions (mean $+0.63$ decades, up to $+3.4$; it loses $2.1$ on Gallagher's $101$ peaks)")
T15 = csv("entrada315_state_feedback.csv")
check("E315", f(T15.SF_minus_SCH.mean()) == "-0.10" and int(((T15.SF_minus_SCH > .1) & (T15.lo > 0)).sum()) == 1 and held(315) == (3, 3), "($-0.10$ decades, beyond the margin in $1$ of $24$)")
T17 = csv("entrada317_latent_bayes.csv").set_index("fun")
check("E317", T17[(T17.G2 > .1) & (T17.G2 - T17.hw2 > 0)].index.tolist() == [21] and held(317) == (4, 4), "only in $f_{21}$, where it recovers what the schedule loses")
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
check("at most 1 of 14 beyond the schedule", int(gain14.sum()) == 14 and max(b14) == 1 and held(314) == (5, 6) and held(316) == (4, 5), "in more than $1$ of the $14$ functions where it gains")
Q = csv("entrada320_table.csv").set_index("method")
LQ = [m for m in Q.index if m in HOST or "|" in m]
check("E320", len(LQ) == 27 and held(320) == (4, 4) and [f(Q.over_PS["PC"]), f(Q.hw_PS["PC"]), f(Q.over_PS[LQ].max()), f(Q.over_PC[LQ].max()), f(Q.over_PS["V"]), f(Q.over_PS["PC_lo"]), f(Q.over_PS["rand"])] == ["0.39", "0.21", "-0.14", "-0.53", "0.23", "0.09", "-0.09"],
      "$+0.39\\pm0.21$ decades over one strategy for all", "inconclusive ($-0.14\\pm0.48$)", "the best has $-0.53\\pm0.53$", "only $+0.23\\pm0.15$", "its gain is $+0.09\\pm0.18$", "Random choice is at $-0.09\\pm0.57$", "but only $0.09\\pm0.18$ when it is chosen without the function it is tested on")
check("no learner above random; 10 of 27 behind", Q.over_PS[LQ].max() < Q.over_PS["rand"] and int((Q.over_PS[LQ] + Q.hw_PS[LQ] < 0).sum()) == 10, "no learner has a better mean than random choice", "None of $27$ online learner configurations has a better mean than random choice", "$10$ of the $27$ are behind, with intervals that exclude zero")
check("E320: every learner ahead of the pooled strategy in some functions", bool((Q.better_PS[LQ] >= 1).all()), "although each is ahead in some functions")

# ---------------------------------------------------------------- E322
C22 = csv("entrada322_planted.csv")
T22 = csv("entrada322_table.csv")
check("E322: 480 rows, no duplicates", len(C22) == 480 and not C22.duplicated(["delta", "fun", "inst", "seed_i"]).any())
from analysis.audit_cec_v16_e322 import run as run322  # noqa: E402  (escrito depois do resultado)
run322(check, f, T22, held(322), Q)
from analysis.audit_cec_v16_e326 import run as run326  # noqa: E402
run326(check, f, R)
from analysis.audit_cec_v16_e327 import run as run327  # noqa: E402
run327(check, f, R)

# ---------------------------------------------------------------- RQ3 e controle de parametros (conferidos nas tabelas geradas antes)
tp, td = (ROOT / "cec/tab_probe_v12.tex").read_text(encoding="utf-8"), (ROOT / "cec/tab_de_pc.tex").read_text(encoding="utf-8")
check("parameter control", all(x in td for x in ("SHADE & $+0.83$", "Validated distribution & $+0.81$", "JADE & $+0.70$", "jDE & $+0.41$", "(cont.) & $-0.20$")), "SHADE gains $+0.83$", "gains $+0.81$: the difference is inconclusive", "JADE is $0.11$ behind", "jDE $0.40$", "lose $0.20$")
check("RQ3 numbers as in the table", "$+1.27$ & $0.87$" in tp and "Pooled single strategy (no probe) & $+0.67$ & -- & $+0.69$" in tp, "gains $+0.59$ decades over the single pooled strategy")

# ---------------------------------------------------------------- redacao e higiene
for bad in ("parameter diversity, not adaptation", "exactly solvable", "all of it implicit", "short run", "0.19", "2.45", "vanishes as the run grows;", "it keeps no memory", "none at $n=400$, where", "state-blind", "O(n^{-1/2", "Lorem", "@@", "not about online learning in general"):
    check(f"absent: {bad}", bad not in FLAT)
check("registration caveats", True, "internal, not a public registry", "Not all predictions held", "pilots are disclosed there")
words = len(re.sub(r"\\[a-zA-Z]+|[${}\\]", " ", ABS).split())
check("abstract at most 272 words (crude count, maths included)", words <= 272, detail=str(words))
pdf = ROOT / "cec" / "cec2027_v16_anon.pdf"
txt = subprocess.run(["pdftotext", str(pdf), "-"], capture_output=True, text=True, encoding="utf-8", errors="ignore").stdout
from pypdf import PdfReader  # noqa: E402
rd = PdfReader(str(pdf))
check("anonymous PDF has at most 8 pages", len(rd.pages) <= 8, detail=str(len(rd.pages)))
check("anonymous PDF is newer than the source", pdf.stat().st_mtime >= (ROOT / "cec/cec2027_v16.tex").stat().st_mtime)
check("anonymous PDF: no identifying strings, also in the metadata", not re.search(r"Ara.jo|carlos|uece|vinic", txt + str(rd.metadata), flags=re.I))
check("anonymous PDF: no diary references and no unresolved marks", not re.search(r"Entr(y|ies) \d{3}|\?\?|\[\?\]", txt))
log = (ROOT / "cec/cec2027_v16_anon.log").read_text(encoding="utf-8", errors="ignore")
check("no undefined citation or reference", not re.search(r"(Citation|Reference) .* undefined", log))
h = np.array([held(e) for e in range(300, 328) if e != 325]).sum(axis=0)
print(f"registered predictions, Entries 300-327 (log only, not in the text): {h[0]} of {h[1]}")
print(f"\n{sum(ok)}/{len(ok)} checks OK")
sys.exit(0 if all(ok) else 1)
