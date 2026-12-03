"""
analysis/audit_cec_v10.py (rascunho v10 do artigo, 01/12/2026)
==============================================================
AUDITORIA NUMERICA do rascunho cec/cec2027_v10.tex (potencial e estrutura). Dois niveis:
 (1) cada numero do texto que vem de um resultado e' recalculado dos arquivos de results/ e conferido, com o trecho EXATO do texto, na tolerancia do ultimo digito (o trecho tem de existir no v10);
 (2) todo numero do v10 que NAO esta no v7 (cec/cec2027_paper.tex, auditado por analysis/audit_cec_claims*.py), NAO esta no v9 auditado e NAO esta na lista do nivel (1) e' listado para conferencia manual (aviso, nao falha).
Uso: python -m analysis.audit_cec_v10
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sstats

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results"
V10 = (ROOT / "cec" / "cec2027_v10.tex").read_text(encoding="utf-8")
V9 = (ROOT / "cec" / "cec2027_v9.tex").read_text(encoding="utf-8")
V7 = (ROOT / "cec" / "cec2027_paper.tex").read_text(encoding="utf-8")


def strip(t):
    t = "\n".join(l for l in t.split("\n") if not l.lstrip().startswith("%"))
    t = re.sub(r"\\input\{[^}]*\}", " ", t)
    return t


TEX10 = strip(V10)
CHECKS = []
SHOWN = set()


def chk(label, snippet, got, shown, tol):
    for s in re.findall(r"\d+(?:\.\d+)?", snippet):
        SHOWN.add(s)
    CHECKS.append((label, snippet, float(got), float(shown), float(tol)))


def main():
    # ------------------------------------------------------------------ laboratorio (Entradas 292, 292b, 292c, 295)
    EX = pd.concat([pd.read_csv(R / "entrada292_lo_exact.csv"), pd.read_csv(R / "entrada292b_lo_exact.csv")]).set_index("cell")
    LT = pd.read_csv(R / "entrada292_table.csv"); LS = pd.read_csv(R / "entrada292b_series.csv"); LP = pd.read_csv(R / "entrada292c_premium.csv")
    T5 = pd.read_csv(R / "entrada295_table.csv"); B5 = pd.read_csv(R / "entrada295_lo_bayes_summary.csv")
    lg = lambda df, c, m, col: float(df[(df.cell == c) & (df.method == m)][col].iloc[0])
    LEARN = ["rg", "grg_def", "grg_tuned"] + [f + s for f in ["ql_std", "ql_rt", "ucb", "pg", "pm", "ap", "etc", "swucb"] for s in ("_def", "_tuned")]
    TUNED = ["grg_tuned", "ql_std_tuned", "ql_rt_tuned", "ucb_tuned", "pg_tuned", "pm_tuned", "ap_tuned", "etc_tuned", "swucb_tuned"]
    best_single = lambda c: max(EX.loc[c, "fixed0"], EX.loc[c, "fixed1"])

    def pair(c, a, b):
        z = np.load(R / f"entrada292_lo_runs_{c}.npz"); d = z[a].astype(np.float64) - z[b].astype(np.float64)
        return d.mean(), 1.645 * d.std(ddof=1) / np.sqrt(len(d))

    th = lambda c: T5[(T5.cell == c) & (T5.learner == "thompson_ideal")].iloc[0]
    my = lambda c, p="ideal": T5[(T5.cell == c) & (T5.learner == f"myopic_{p}")].iloc[0]
    CELLS7 = ["X10", "X25", "X40", "XN200", "X400", "X800", "X1600"]
    het = ["X40", "XN200", "X400", "X800"]
    bestgen = {c: float(lg(LS, c, "ap_tuned", "cap_rand")) for c in het}
    # resumo
    chk("resumo captura generica maxima", r"generic learners capture at most $0.64$ of the informed headroom", bestgen["X800"], 0.64, 0.006)
    d7 = [th(c).diff_vs_sched for c in CELLS7]
    chk("resumo vantagem min", r"beat it by $0.7$ to $3.3$ points", min(d7), 0.7, 0.06); chk("resumo vantagem max", r"beat it by $0.7$ to $3.3$ points", max(d7), 3.3, 0.06)
    e7 = [th(c).efficiency for c in CELLS7]
    chk("resumo eficiencia min", r"realising $0.25$ to $0.89$ of the potential", min(e7), 0.25, 0.006); chk("resumo eficiencia max", r"realising $0.25$ to $0.89$ of the potential", max(e7), 0.89, 0.006)
    S6 = pd.read_csv(R / "entrada296_summary.csv").set_index("host")
    prac = S6.loc[["de_strategy", "de_pc", "sched"]]
    chk("73 sem potencial (resumo)", r"in $73$ of $90$ cells of differential-evolution strategy selection", prac.cells_without_potential.sum(), 73, 0); chk("90 celulas (resumo)", r"in $73$ of $90$ cells of differential-evolution strategy selection", prac.n_cells.sum(), 90, 0)
    chk("73 sem potencial (introducao)", r"the potential is absent in $73$ of $90$ practical cells", prac.cells_without_potential.sum(), 73, 0)
    G4 = pd.read_csv(R / "entrada294c_gains.csv", index_col=0)
    chk("SHADE contra a distribuicao (resumo)", r"a validated static distribution ($+0.02$ decades)", (G4.shade - G4.val_dist).mean(), 0.02, 0.0051)
    ENT = ("292", "292b", "292c", "293", "294", "294b", "294c", "295", "297", "298")
    ok = 27 + sum(int(pd.read_csv(R / f"entrada{n}_predictions.csv").ok.sum()) for n in ENT)                       # Entries 286-291 wrote no CSV: 27 of 56 counted in the diary
    tot = 56 + sum(len(pd.read_csv(R / f"entrada{n}_predictions.csv")) for n in ENT)
    chk("previsoes ok (resumo)", r"($96$ of $152$ held)", ok, 96, 0); chk("previsoes total (resumo)", r"($96$ of $152$ held)", tot, 152, 0)
    chk("previsoes ok (limitacoes)", r"and $96$ of $152$ predictions held", ok, 96, 0)
    # homogeneo
    e = EX.loc["H40"]
    chk("lab exato aleatorio", r"$82.5$ for random choice", e.rand, 82.5, 0.05); chk("lab exato RLS1", r"$80.0$ for RLS$_1$", e.fixed0, 80.0, 0.05); chk("lab exato RLS2", r"$79.5$ for RLS$_2$", e.fixed1, 79.5, 0.05)
    chk("lab exato mistura", r"$82.6$ for the best mixture", e.mix, 82.6, 0.05); chk("lab exato cronograma", r"$91.8$ for the best schedule", e.sched, 91.8, 0.05); chk("lab exato otimo", r"$92.2$ for the optimum", e.dyn_class, 92.2, 0.05)
    chk("lab acao unica abaixo do aleatorio", r"the best single action is $2.5$ points", e.rand - best_single("H40"), 2.5, 0.05); chk("lab folga", r"the headroom is $9.6$ points", e.dyn_class - e.rand, 9.6, 0.0501)
    cs = lambda c, m: (lg(LT, c, m, "mean") - best_single(c)) / (EX.loc[c, "dyn_class"] - best_single(c))
    chk("lab cronograma H40", r"reaches $0.98$ of the headroom over the best action", cs("H40", "sched_val"), 0.98, 0.006)
    gains_cap = [lg(LT, c, m, "cap_rand") for c in ("H40", "N200") for m in ("grg_tuned", "ql_std_def", "ql_rt_def", "pm_def", "ap_tuned")]
    chk("lab captura min", r"capture $0.14$--$0.33$ of the headroom", min(gains_cap), 0.14, 0.006); chk("lab captura max", r"capture $0.14$--$0.33$ of the headroom", max(gains_cap), 0.33, 0.006)
    chk("lab AP", r"(AP and PM $+2.5$ points", lg(LT, "H40", "ap_tuned", "gain_vs_rand"), 2.5, 0.05)
    chk("lab QL rt", r"Q-Learning $+1.9$ to $+2.2$", lg(LT, "H40", "ql_rt_def", "gain_vs_rand"), 1.9, 0.05); chk("lab QL std", r"Q-Learning $+1.9$ to $+2.2$", lg(LT, "H40", "ql_std_def", "gain_vs_rand"), 2.2, 0.05)
    chk("lab GRG", r"GRG $+1.2$)", lg(LT, "H40", "grg_tuned", "gain_vs_rand"), 1.2, 0.05)
    chk("lab AP sobre a acao N200", r"beat the validated action by up to $6.0$", lg(LT, "N200", "ap_tuned", "gain_vs_rand") - lg(LT, "N200", "static_val", "gain_vs_rand"), 6.0, 0.05)
    chk("lab cronograma ganho", r"the validated schedule gains $+9.3$ ($0.97$)", lg(LT, "H40", "sched_val", "gain_vs_rand"), 9.3, 0.05); chk("lab cronograma captura", r"gains $+9.3$ ($0.97$)", lg(LT, "H40", "sched_val", "cap_rand"), 0.97, 0.006)
    d, h = pair("H40", "sched_val", "ap_tuned")
    chk("lab premio H40", r"beats the best learner by $6.8$ points", d, 6.8, 0.05); chk("lab premio H40 IC", r"(paired interval $\pm0.13$)", h, 0.13, 0.006)
    chk("lab sem folga", r"no learner captures more than $0.24$ of the static gain", max(lg(LT, "H10", m, "cap_static") for m in LEARN), 0.24, 0.006)
    chk("lab teto ganho", r"none gains more than $0.9$ points", max(lg(LT, "H60", m, "gain_vs_rand") for m in LEARN), 0.9, 0.05)
    chk("lab proxy max", r"($-0.3$ to $-6.4$).", max(lg(LT, "P25", m, "gain_vs_rand") for m in TUNED), -0.3, 0.05); chk("lab proxy min", r"($-0.3$ to $-6.4$).", min(lg(LT, "P25", m, "gain_vs_rand") for m in TUNED), -6.4, 0.05)
    # qualidade oculta: o potencial e os genericos
    inf = lambda c: th(c).informed_exact - th(c).sched_val
    chk("potencial n=100", r"the informed oracle is $3.2$ points above the schedule validated on separate runs at $n=100$", inf("X40"), 3.2, 0.05)
    big = [inf(c) for c in ("XN200", "X400", "X800", "X1600")]
    chk("potencial n maior min", r"and $3.3$--$3.7$ at larger sizes", min(big), 3.3, 0.05); chk("potencial n maior max", r"and $3.3$--$3.7$ at larger sizes", max(big), 3.7, 0.05)
    shc = [lg(LS, c, "sched_val", "cap_rand") for c in het] + [float(LP[LP.cell == "X1600"].sched_capture.iloc[0])]
    chk("lab cronograma HET min", r"The schedule captures $0.68$--$0.71$ of the informed headroom", min(shc), 0.68, 0.006); chk("lab cronograma HET max", r"The schedule captures $0.68$--$0.71$ of the informed headroom", max(shc), 0.71, 0.006)
    for c, v in zip(het, (0.44, 0.48, 0.52, 0.64)):
        chk(f"lab AP HET {c}", r"the best generic learner (AP) $0.44$, $0.48$, $0.52$ and $0.64$ for $n=100$ to $800$", bestgen[c], v, 0.006)
    prem = {c: LP[(LP.cell == c) & (LP.learner == "ap_def")].iloc[0] for c in het + ["X1600"]}
    for c, v in zip(het, (2.95, 2.55, 1.89, 0.60)):
        chk(f"lab premio AP {c}", r"its paired offline premium falls $+2.95$, $+2.55$, $+1.89$, $+0.60$ points", prem[c].premium, v, 0.006)
    chk("lab premio AP 1600", r"up to $n=1600$ ($+1.05\pm0.19$)", prem["X1600"].premium, 1.05, 0.006); chk("lab premio AP 1600 IC", r"($+1.05\pm0.19$)", prem["X1600"].half_ci90, 0.19, 0.006)
    # estrutura
    chk("Thompson vantagem min", r"by $+0.69$ to $+3.31$ points", min(d7), 0.69, 0.006); chk("Thompson vantagem max", r"by $+0.69$ to $+3.31$ points", max(d7), 3.31, 0.006)
    hw = [th(c).hw90 for c in CELLS7]
    chk("Thompson IC min", r"(paired $90\%$ intervals of $\pm0.1$ to $\pm0.2$)", min(hw), 0.1, 0.006); chk("Thompson IC max", r"(paired $90\%$ intervals of $\pm0.1$ to $\pm0.2$)", max(hw), 0.2, 0.021)
    over = [th(c)["mean"] - th(c).best_generic_mean for c in CELLS7]
    chk("Thompson sobre o melhor generico min", r"and the best generic learner by $2.5$ to $4.4$", min(over), 2.5, 0.05); chk("Thompson sobre o melhor generico max", r"and the best generic learner by $2.5$ to $4.4$", max(over), 4.4, 0.05)
    e100 = [th(c).efficiency for c in ("X10", "X25", "X40")]
    chk("eficiencia n=100 min", r"its efficiency is $0.25$--$0.44$ at $n=100$", min(e100), 0.25, 0.006); chk("eficiencia n=100 max", r"its efficiency is $0.25$--$0.44$ at $n=100$", max(e100), 0.44, 0.006)
    chk("eficiencia n=1600", r"and rises to $0.89$ at $n=1600$", th("X1600").efficiency, 0.89, 0.006)
    chk("falta n=100", r"falls from $2.1$ to $0.4$ points", th("X40").shortfall, 2.1, 0.05); chk("falta n=1600", r"falls from $2.1$ to $0.4$ points", th("X1600").shortfall, 0.4, 0.05)
    chk("distancia cronograma-oraculo min", r"stays at $3.2$--$3.7$", min([inf("X40")] + big), 3.2, 0.05); chk("distancia cronograma-oraculo max", r"stays at $3.2$--$3.7$", max([inf("X40")] + big), 3.7, 0.05)
    chk("teto: potencial", r"the exact potential is $0.3$ points", inf("X60"), 0.3, 0.05); chk("teto: diferenca", r"the gain is $-0.03\pm0.04$", th("X60").diff_vs_sched, -0.03, 0.006); chk("teto: IC", r"$-0.03\pm0.04$", th("X60").hw90, 0.04, 0.006)
    rb = [th(c).diff_vs_sched for c in ()]  # placeholder (kept empty on purpose)
    thr = [T5[(T5.cell == c) & (T5.learner == f"thompson_{p}")].iloc[0].diff_vs_sched for c in ("X40", "X400") for p in ("misspec", "fine")]
    chk("robustez Thompson min", r"Thompson keeps $+0.9$ to $+2.3$ points", min(thr), 0.9, 0.06); chk("robustez Thompson max", r"Thompson keeps $+0.9$ to $+2.3$ points", max(thr), 2.3, 0.06)
    chk("miope prior errada X40", r"falls to $-0.27$ and $-0.11$ with the wrong prior", my("X40", "misspec").diff_vs_sched, -0.27, 0.006); chk("miope prior errada X400", r"falls to $-0.27$ and $-0.11$ with the wrong prior", my("X400", "misspec").diff_vs_sched, -0.11, 0.006)
    chk("miope grade fina X40", r"and to $+0.4$ and $+0.6$ with the fine grid", my("X40", "fine").diff_vs_sched, 0.4, 0.06); chk("miope grade fina X400", r"and to $+0.4$ and $+0.6$ with the fine grid", my("X400", "fine").diff_vs_sched, 0.6, 0.06)
    P5 = pd.read_csv(R / "entrada295_predictions.csv").set_index("id")
    m_ = re.search(r"\+([\d.]+)\+-([\d.]+)", str(P5.loc["B12", "detail"]))
    chk("Thompson contra Bayes em X800", r"Thompson is ahead of it by $+0.91\pm0.23$", float(m_.group(1)), 0.91, 0.006); chk("Thompson contra Bayes em X800 IC", r"$+0.91\pm0.23$", float(m_.group(2)), 0.23, 0.006)
    # proposicao
    t_prop = (ROOT / "tests" / "test_lo_proposition_entrada295.py").read_text(encoding="utf-8")
    chk("proposicao: 1.500 politicas", r"$1{,}500$ random Markov policies", float("1500" in t_prop), 1, 0)
    chk("proposicao: sete politicas", r"tested against seven policies", len(re.findall(r"^\s+lambda m, s, hist:", t_prop, flags=re.M)), 7, 0)
    # ------------------------------------------------------------------ potencial nos hospedeiros praticos (Entrada 296)
    chk("296 sem potencial", r"In $73$ of them the informed policy", prac.cells_without_potential.sum(), 73, 0)
    chk("296 alem da margem sem potencial", r"beats the competitor beyond the margin in $9$ ($12\%$)", prac.without_potential_net_beyond.sum(), 9, 0); chk("296 percentual", r"($12\%$)", 100 * prac.without_potential_net_beyond.sum() / prac.cells_without_potential.sum(), 12, 0.5)
    chk("296 laboratorio", r"in $7$ of the $7$ cells with potential", S6.loc["lab", "with_potential_net_beyond"], 7, 0); chk("296 laboratorio com potencial", r"in $7$ of the $7$ cells with potential", S6.loc["lab", "cells_with_potential"], 7, 0)
    C6 = pd.read_csv(R / "entrada296_cells.csv")
    chk("296 potencial maximo das estrategias", r"(at most $0.10$ decades)", C6[C6.host == "de_strategy"].phi.max(), 0.10, 0.006)
    chk("2x2: 9 de 73", r"practical hosts: $9$ of $73$ cells beyond the margin", prac.without_potential_net_beyond.sum(), 9, 0)
    chk("2x2: teto", r"no potential, no gain ($-0.03\pm0.04$)", th("X60").diff_vs_sched, -0.03, 0.006)
    chk("2x2: captura maxima", r"best capture $0.64$, below the validated schedule", bestgen["X800"], 0.64, 0.006)
    chk("discussao: potencial min", r"($2.8$ to $4.5$ points)", min(inf(c) for c in CELLS7), 2.8, 0.05); chk("discussao: potencial max", r"($2.8$ to $4.5$ points)", max(inf(c) for c in CELLS7), 4.5, 0.05)
    chk("discussao: 73 de 90", r"nearly absent in $73$ of $90$ practical cells", prac.cells_without_potential.sum(), 73, 0)
    # ------------------------------------------------------------------ DE: estrategias (Entradas 289, 291, 293)
    G = pd.read_csv(R / "entrada289_cells.csv").set_index("fun")
    G3 = pd.read_csv(R / "entrada293_gains.csv", index_col=0)
    FAM3 = ["ql_rt", "ucb", "pg", "pm", "ap", "ql_rt_rel", "ucb_rel", "pg_rel", "pm_rel", "ap_rel", "grg_success", "grg_rel", "swucb_success", "swucb_rel"]
    wp = lambda x: float(sstats.wilcoxon(x).pvalue)
    no89 = ~G3.index.isin([8, 9])
    vs, ps = G3["validated_single"], G3["pooled_single"]
    dm3, ds3 = G3["mix_val"] - vs, G3["sched_val"] - vs
    chk("DE media da acao validada", r"gains $+1.14$ decades on average (up to $8.4$)", vs.mean(), 1.14, 0.0051); chk("DE maximo", r"(up to $8.4$)", vs.max(), 8.4, 0.051)
    chk("DE media sem Rosenbrock", r"($+0.54$ without them)", vs[no89].mean(), 0.54, 0.0051)
    chk("DE diferenca da mistura", r"adds $+0.31$ and $+0.32$", dm3.mean(), 0.31, 0.0051); chk("DE diferenca do cronograma", r"adds $+0.31$ and $+0.32$", ds3.mean(), 0.32, 0.0051)
    chk("DE p da mistura", r"(signed-rank $p=0.010$ and $0.013$", wp(dm3), 0.010, 0.0006); chk("DE p do cronograma", r"(signed-rank $p=0.010$ and $0.013$", wp(ds3), 0.013, 0.0006)
    chk("DE mediana da diferenca", r"median difference $0.00$;", max(abs(dm3.median()), abs(ds3.median())), 0.0, 0.0051)
    chk("DE cronograma a frente", r"the schedule is ahead by at least $0.1$ decade in $9$ functions and behind in none", int((ds3 >= 0.1).sum()), 9, 0); chk("DE cronograma atras", r"and behind in none)", int((ds3 <= -0.1).sum()), 0, 0)
    lab3 = vs - ps
    chk("DE valor do rotulo", r"($+0.47$ decades over the best single strategy of the pool", lab3.mean(), 0.47, 0.0051)
    chk("DE rotulo a favor", r"a gain of at least $0.1$ in $13$ functions and a loss in none)", int((lab3 >= 0.1).sum()), 13, 0); chk("DE rotulo contra", r"and a loss in none)", int((lab3 <= -0.1).sum()), 0, 0)
    mm = G3[FAM3].mean()
    chk("DE nenhum aprendiz ajustado ganha", r"None of fourteen learners tuned per function gains over random choice", float(mm.max() < 0), 1, 0)
    chk("DE maior media", r"the mean gain runs from $-0.05$ to $-1.50$ decades", mm.max(), -0.05, 0.0051); chk("DE menor media", r"the mean gain runs from $-0.05$ to $-1.50$ decades", mm.min(), -1.50, 0.0051)
    pz = pd.Series({k: wp(G3[k]) for k in FAM3})
    chk("DE aprendizes sem diferenca de zero", r"six learners are indistinguishable from zero", int((pz >= 0.05).sum()), 6, 0)
    chk("DE aprendizes piores", r"eight are worse ($p<0.05$)", int((pz < 0.05).sum()), 8, 0); chk("DE p dos piores", r"eight are worse ($p<0.05$)", float(pz[pz < 0.05].max() < 0.05), 1, 0)
    dv = pd.DataFrame({k: vs - G3[k] for k in FAM3})
    chk("DE vantagem minima da validada", r"is ahead of every one by $1.2$ to $2.6$", dv.mean().min(), 1.2, 0.051); chk("DE vantagem maxima da validada", r"is ahead of every one by $1.2$ to $2.6$", dv.mean().max(), 2.6, 0.051)
    rel12 = [k for k in FAM3 if k.endswith("_rel") and G3.loc[12, k] > G3.loc[12, "validated_single"]]
    chk("DE funcao 12: aprendizes", r"five learners with the aligned credit gain $1.8$ to $2.3$ decades", len(rel12), 5, 0)
    chk("DE funcao 12: menor", r"gain $1.8$ to $2.3$ decades", min(G3.loc[12, k] for k in rel12), 1.8, 0.051); chk("DE funcao 12: maior", r"gain $1.8$ to $2.3$ decades", max(G3.loc[12, k] for k in rel12), 2.3, 0.051)
    chk("DE funcao 12: validada", r"more than the validated strategy ($1.3$)", G3.loc[12, "validated_single"], 1.3, 0.051)
    # ------------------------------------------------------------------ DE: controle de parametros (Entradas 294, 294b, 294c)
    wd = lambda a, b: float(sstats.wilcoxon(G4[a] - G4[b]).pvalue)
    chk("PCM par validado", r"the validated pair gains $+0.68$ decades over random pairs of the grid", G4.val_single.mean(), 0.68, 0.0051)
    chk("PCM mistura", r"a validated mixture $+0.79$", G4.mix_val.mean(), 0.79, 0.0051); chk("PCM cronograma", r"and a schedule $+0.74$", G4.sched_val.mean(), 0.74, 0.0051)
    chk("PCM jDE", r"jDE gains $+0.41$", G4.jde.mean(), 0.41, 0.0051); chk("PCM JADE", r"JADE $+0.70$", G4.jade.mean(), 0.70, 0.0051); chk("PCM SHADE", r"and SHADE $+0.83$", G4.shade.mean(), 0.83, 0.0051)
    chk("PCM SHADE sobre o par", r"($+0.14$ over the validated pair", (G4.shade - G4.val_single).mean(), 0.14, 0.0051); chk("PCM p SHADE sobre o par", r"signed-rank $p=0.26$", wd("shade", "val_single"), 0.26, 0.006)
    chk("PCM sem f21", r"carried by function $21$: $+0.02$ without it", (G4.shade - G4.val_single).drop(21).mean(), 0.02, 0.0051)
    chk("PCM distribuicao validada", r"which gains $+0.81$", G4.val_dist.mean(), 0.81, 0.0051)
    sd = G4.shade - G4.val_dist
    chk("PCM SHADE contra a distribuicao", r"($+0.016$ decades", sd.mean(), 0.016, 0.0006)
    chk("PCM a frente", r"ahead by at least $0.1$ decade in $7$ functions, behind in $3$", int((sd >= 0.1).sum()), 7, 0); chk("PCM atras", r"behind in $3$ with larger losses", int((sd <= -0.1).sum()), 3, 0)
    bs = sd.to_numpy()[np.random.default_rng(1).integers(0, len(sd), (20000, len(sd)))].mean(1)                 # percentile bootstrap over the functions (unit = function), seed 1
    chk("PCM IC90 do SHADE (inferior)", r"$90\%$ interval $[-0.14,+0.17]$", np.percentile(bs, 5), -0.14, 0.006); chk("PCM IC90 do SHADE (superior)", r"$90\%$ interval $[-0.14,+0.17]$", np.percentile(bs, 95), 0.17, 0.006)
    chk("PCM JADE", r"JADE is $0.11$ behind", -(G4.jade - G4.val_dist).mean(), 0.11, 0.006); chk("PCM jDE atras", r"and jDE $0.40$", -(G4.jde - G4.val_dist).mean(), 0.40, 0.006)
    dd = G4.val_dist - G4.val_single
    chk("PCM espaco mais rico medio", r"worth $+0.13$ decades on average and $+1.7$ in one function", dd.mean(), 0.13, 0.0051); chk("PCM espaco mais rico maximo", r"and $+1.7$ in one function", dd.max(), 1.7, 0.051)
    P294b = pd.read_csv(R / "entrada294b_predictions.csv")
    rho = re.search(r"([+-]?\d\.\d+)", str(P294b[P294b.id == "N14"].iloc[0].detail))
    chk("PCM correlacao do potencial", r"(rank correlation $+0.40$ with its gain over the pair)", float(rho.group(1)), 0.40, 0.006)
    # ------------------------------------------------------------------ escalonamento e roteamento (Entradas 286, 288)
    E = pd.read_csv(R / "entrada286_estimators.csv")
    g = lambda est: E[(E.conjunto == "69 CEC") & (E.estimador == est)].iloc[0]
    r_, f_ = g("razao_de_somas"), g("fieller_sobre_totais_por_cluster")
    chk("captura", r"captures $0.157$ ($0.137$--$0.189$) of its gain", r_.estimativa, 0.157, 0.0006); chk("IC cluster", r"($0.137$--$0.189$)", r_.lo, 0.137, 0.0006); chk("IC cluster hi", r"($0.137$--$0.189$)", r_.hi, 0.189, 0.0006)
    CP = pd.read_csv(R / "entrada286_coupling.csv"); c = CP[(CP.conjunto == "69 CEC") & (CP.escopo == "todas")].iloc[0]
    chk("Spearman", r"(rank correlation $0.78$);", c.S_completo, 0.78, 0.006)
    P = pd.read_csv(R / "entrada286_pools.csv")
    chk("pool acao unica", r"a single action is worse than random choice ($-0.07$ points)", P[(P.espaco == "S5") & (P.metodo == "pool")].ganho_pp.iloc[0], -0.07, 0.006)
    # ------------------------------------------------------------------ mecanismos (Entradas 287, 288)
    O = pd.concat([pd.read_csv(f) for f in sorted((R).glob("order288_*.csv"))], ignore_index=True)
    OC = pd.read_csv(R / "entrada288_cells.csv"); c0, c1 = OC[OC.tie == 0], OC[OC.tie == 1]
    chk("celulas com efeito de ordem", r"in $17$ of $19$ cells for the standard learner and none with random ties", (c0.p < 0.05).sum(), 17, 0); chk("sem efeito com desempate aleatorio", r"in $17$ of $19$ cells for the standard learner and none with random ties", (c1.p < 0.05).sum(), 0, 0)
    chk("84%", r"explains $84\%$ of the observed share", O[O.tie == 0].bound.mean() / O[O.tie == 0].share_first.mean() * 100, 84, 0.6)
    D = pd.read_csv(R / "entrada287_cells.csv")
    chk("positivas por acao por execucao", r"the median is $0.58$ positive rewards per action per run", D.pos_per_arm_run.median(), 0.58, 0.006)
    chk("bandido superestima", r"overstates the gain of a fixed action $5.75$ times", (1000 * D.delta_cf / D.g_val)[(D.g_val >= 0.05) & (D.delta_cf > 0)].median(), 5.75, 0.006)
    AL = pd.read_csv(R / "entrada289c_alignment.csv")
    chk("sucesso maximo = validada", r"is the validated one in only $5$ of $24$ functions", AL.coincidem.sum(), 5, 0)
    # ------------------------------------------------------------------ Fase 3: sonda e compromisso com o rotulo oculto (Entradas 297 e 298)
    from analysis import report_entrada297_de_probe as AN
    sel7 = json.loads((R / "entrada297_selected.json").read_text(encoding="utf-8"))
    runs7 = pd.read_csv(R / "entrada297_runs.csv"); fm7 = runs7.groupby("fun").mean(numeric_only=True).reindex(AN.FUNS)
    G7 = pd.read_csv(R / "entrada297_gains.csv", index_col=0); C7 = pd.read_csv(R / "entrada297_cells.csv"); P7 = pd.read_csv(R / "entrada297_predictions.csv").set_index("id")
    PH = pd.read_csv(R / "entrada297_posthoc_fixed.csv", index_col=0)
    pot7, net7 = fm7.pooled - fm7.label, fm7.pooled - fm7.bayes
    eff7 = lambda k: float((fm7.pooled - fm7[k]).mean() / pot7.mean())
    chk("DE K escolhido", r"$K=200$ and the shrinkage were chosen on the tuning runs only", sel7["K"], 200, 0)
    chk("DE acuracia", r"The function is recognised in $0.82$ of the test runs", fm7.acc.mean(), 0.82, 0.006); chk("DE potencial do rotulo na familia", r"the label is worth $+0.61$ decades within the family", pot7.mean(), 0.61, 0.0051)
    chk("DE ganho liquido", r"The Bayes learner gains $+0.61$ decades over the pooled commit", net7.mean(), 0.61, 0.0051)
    lo_, hi_ = AN.boot_ci(net7)
    chk("DE IC90 inferior", r"(90\% interval $+0.20$ to $+1.13$)", lo_, 0.20, 0.006); chk("DE IC90 superior", r"(90\% interval $+0.20$ to $+1.13$)", hi_, 1.13, 0.006)
    chk("DE eficiencia Bayes", r"an efficiency of $0.99$ (MAP $1.00$, $k$-NN $0.98$)", eff7("bayes"), 0.99, 0.006); chk("DE eficiencia MAP", r"(MAP $1.00$, $k$-NN $0.98$)", eff7("map"), 1.00, 0.006); chk("DE eficiencia kNN", r"$k$-NN $0.98$", eff7("knn"), 0.98, 0.006)
    best14 = max(G7[k].mean() for k in AN.FAM14)
    chk("DE sobre o melhor dos 14", r"beats the best of the fourteen generic learners by $0.91$ decades", G7.bayes.mean() - best14, 0.91, 0.006)
    chk("DE ridge sem classe", r"without a class, realises only $0.57$", eff7("direct"), 0.57, 0.006)
    chk("DE Spearman do potencial", r"(rank correlation $0.82$)", P7.loc["C7", "value"], 0.82, 0.006)
    chk("DE celulas com potencial (297)", r"it is realised in $7$ of the $7$ functions with potential", int((C7.phi >= 0.1).sum()), 7, 0); chk("DE alem da margem com potencial (297)", r"it is realised in $7$ of the $7$ functions with potential", int(((C7.phi >= 0.1) & (C7.net > 0.1)).sum()), 7, 0)
    chk("DE alem da margem sem potencial (297)", r"the learner is beyond the margin in $1$ of the $17$ without it", int(((C7.phi < 0.1) & (C7.net > 0.1)).sum()), 1, 0); chk("DE celulas sem potencial (297)", r"in $1$ of the $17$ without it", int((C7.phi < 0.1).sum()), 17, 0)
    chk("DE custo da sonda (297)", r"leave the pooled commit $0.43$ decades below the single strategy of the pool", G7.pooled_single.mean() - G7.pooled.mean(), 0.43, 0.0051)
    d7s = G7.bayes - G7.pooled_single
    chk("DE Bayes sobre a agrupada unica (297)", r"the learner is ahead by only $+0.18$", d7s.mean(), 0.18, 0.0051)
    chk("DE a frente (297)", r"by at least $0.1$ decade in $12$ functions, behind in $6$; post hoc)", int((d7s >= 0.1).sum()), 12, 0); chk("DE atras (297)", r"in $12$ functions, behind in $6$; post hoc)", int((d7s <= -0.1).sum()), 6, 0)
    chk("DE abaixo da validada (297)", r"it stays $0.29$ below the strategy validated per function", -(G7.bayes - G7.validated_single).mean(), 0.29, 0.0051); chk("DE abaixo do cronograma (297)", r"and $0.61$ below the validated schedule", -(G7.bayes - G7.sched_val).mean(), 0.61, 0.0051)
    chk("DE concentracao (297)", r"carry $86\%$ of it here", 100 * pot7.loc[[8, 9, 12]].sum() / pot7.sum(), 86, 0.6); chk("DE sem as tres (297)", r"and without them it is $0.10$ decades", pot7.drop([8, 9, 12]).mean(), 0.10, 0.006)
    tune7 = pd.read_csv(R / "de_probe_tune_entrada297.csv"); test7 = pd.read_csv(R / "de_probe_test_entrada297.csv")
    lo7 = AN.lofo(tune7, test7, int(sel7["K"]), float(sel7["shrink"]), "mix"); nl = lo7.pooled - lo7.bayes
    chk("DE LOFO medio", r"the net gain is $+0.02$ on average", nl.mean(), 0.02, 0.0051); chk("DE LOFO pior", r"it loses up to $5.6$ decades (function $5$)", -nl.min(), 5.6, 0.051); chk("DE LOFO pior funcao", r"(function $5$)", int(nl.idxmin()), 5, 0)
    chk("DE LOFO perdas", r"and in $4$ functions at least $0.1$ decade", int((nl <= -0.1).sum()), 4, 0)
    chk("DE LOFO perde o potencial", r"the potential disappears in functions $12$ and $16$", float(nl.loc[12] < 0.1 and nl.loc[16] < 0.1 and pot7.loc[12] > 0.5 and pot7.loc[16] > 0.5), 1, 0)
    # confirmacao em instancias novas (Entrada 298)
    G8 = pd.read_csv(R / "entrada298_gains.csv", index_col=0); C8 = pd.read_csv(R / "entrada298_cells.csv"); P8 = pd.read_csv(R / "entrada298_predictions.csv").set_index("id")
    d8 = G8.bayes_fixed - G8.pooled_single; d8m = G8.bayes_mix - G8.pooled_single
    chk("298 acuracia da sonda fixa", r"The function is recognised in $0.87$ of the runs", P8.loc["D8", "value"], 0.87, 0.006)
    chk("298 ganho do Bayes de sonda fixa", r"the learner gains $+1.27$ decades over random choice", G8.bayes_fixed.mean(), 1.27, 0.0051)
    chk("298 sobre a agrupada unica", r"$+0.59$ over the single strategy of the pool", d8.mean(), 0.59, 0.0051); chk("298 p do sinal-posto", r"(signed-rank $p=0.002$;", float(sstats.wilcoxon(d8).pvalue), 0.002, 0.0006)
    chk("298 a frente", r"ahead by at least $0.1$ decade in $13$ functions, behind in $2$)", int((d8 >= 0.1).sum()), 13, 0); chk("298 atras", r"in $13$ functions, behind in $2$)", int((d8 <= -0.1).sum()), 2, 0)
    chk("298 contra a validada", r"is level with the strategy validated per function that knows the label ($+0.01$)", (G8.bayes_fixed - G8.validated_strategy).mean(), 0.01, 0.0051)
    chk("298 eficiencia da sonda fixa", r"an efficiency of $0.87$", (G8.bayes_fixed.mean() - G8.pooled_fixed.mean()) / (G8.label_fixed.mean() - G8.pooled_fixed.mean()), 0.87, 0.006)
    chk("298 eficiencia da sonda que explora", r"The random-strategy probe realises $0.99$ of its potential", (G8.bayes_mix.mean() - G8.pooled_mix.mean()) / (G8.label_mix.mean() - G8.pooled_mix.mean()), 0.99, 0.006)
    chk("298 sonda que explora sobre a agrupada unica", r"but is only $+0.26$ over the single strategy of the pool", d8m.mean(), 0.26, 0.0051); chk("298 p da sonda que explora", r"($p=0.17$)", float(sstats.wilcoxon(d8m).pvalue), 0.17, 0.006)
    chk("298 custo da sonda aleatoria", r"because the probe costs $0.29$ decades", G8.pooled_single.mean() - G8.pooled_mix.mean(), 0.29, 0.0051)
    w_ = C8[(C8.host == "de_probe_mix") | (C8.host == "de_probe_fixed")]
    chk("298 celulas com potencial", r"beyond the margin in $18$ of the $19$ cells with potential", int((w_.phi >= 0.1).sum()), 19, 0); chk("298 alem da margem com potencial", r"beyond the margin in $18$ of the $19$ cells with potential", int(((w_.phi >= 0.1) & (w_.net > 0.1)).sum()), 18, 0)
    chk("298 sem potencial", r"and in none of the $29$ without it", int((w_.phi < 0.1).sum()), 29, 0); chk("298 alem da margem sem potencial", r"and in none of the $29$ without it", int(((w_.phi < 0.1) & (w_.net > 0.1)).sum()), 0, 0)
    chk("298 previsoes", r"Nine of the ten predictions registered for this confirmation held", int(P8.ok.sum()), 9, 0); chk("298 previsoes total", r"Nine of the ten predictions", len(P8), 10, 0)
    chk("298 concentracao", r"($32\%$ of the potential in the three functions above, instead of $86\%$)", 100 * (G8.label_fixed - G8.pooled_fixed).loc[[8, 9, 12]].sum() / (G8.label_fixed - G8.pooled_fixed).sum(), 32, 0.6)
    chk("resumo: eficiencia 0,99 e ridge 0,57", r"realises $0.99$ of the potential of the label against $0.57$ for a class-free regression", eff7("bayes"), 0.99, 0.006); chk("resumo: ridge", r"against $0.57$ for a class-free regression", eff7("direct"), 0.57, 0.006)
    chk("resumo: sonda sem custo", r"beats the best class-agnostic strategy by $0.59$ decades on fresh instances", d8.mean(), 0.59, 0.0051)
    chk("discussao: eficiencia e ridge", r"$0.99$ of the potential, $0.57$ for a class-free regression)", eff7("bayes"), 0.99, 0.006); chk("discussao: perda", r"for a function never seen it loses up to $5.6$ decades", -nl.min(), 5.6, 0.051)
    chk("discussao: custo da sonda aleatoria", r"the random probe costs $0.29$ to $0.43$ decades", G7.pooled_single.mean() - G7.pooled.mean(), 0.43, 0.0051); chk("discussao: custo da sonda aleatoria (298)", r"the random probe costs $0.29$ to $0.43$ decades", G8.pooled_single.mean() - G8.pooled_mix.mean(), 0.29, 0.0051)
    chk("discussao: sonda sem custo", r"beats the best class-agnostic strategy by $0.59$ decades on fresh instances.", d8.mean(), 0.59, 0.0051)
    chk("2x2: eficiencia", r"efficiency $0.87$--$0.99$ for known functions", (G8.bayes_fixed.mean() - G8.pooled_fixed.mean()) / (G8.label_fixed.mean() - G8.pooled_fixed.mean()), 0.87, 0.006)
    # ------------------------------------------------------------------ avaliacao
    bad = 0
    for label, snippet, got, shown, tol in CHECKS:
        in_tex = snippet in TEX10
        ok_ = in_tex and abs(got - shown) <= tol + 1e-12
        if not ok_:
            bad += 1
            print(f"FALHA  {label}: {'trecho NAO esta no v10; ' if not in_tex else ''}calculado {got:.6g}, no texto {shown:.6g} (tolerancia {tol:g}) | {snippet[:80]}")
    print(f"{len(CHECKS) - bad}/{len(CHECKS)} verificacoes OK")
    SHOWN.update({"1.15", "3.3"})                                                                               # layout width of the 2x2 table column; 3.3 is its other column width
    toks10 = set(re.findall(r"\d+(?:\.\d+)?", re.sub(r"\\(?:ref|label|cite|includegraphics|bibliography\w*|usepackage|documentclass)\{[^}]*\}", " ", TEX10)))
    toks7 = set(re.findall(r"\d+(?:\.\d+)?", strip(V7)))
    pend = sorted(t for t in toks10 if t not in toks7 and t not in SHOWN and len(t) > 0)
    print(f"numeros do v10 fora do v7 e da lista verificada (conferir a mao; {len(pend)}): {' '.join(pend)}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
