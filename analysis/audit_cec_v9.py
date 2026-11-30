"""
analysis/audit_cec_v9.py (rascunho v9 do artigo do CEC, 22/11/2026)
=====================================================================
AUDITORIA NUMERICA do rascunho cec/cec2027_v9.tex. Dois niveis:
 (1) os numeros NOVOS dos Ciclos 53 a 56 (estimandos, teste de ordem, deplecao, evolucao diferencial, credito alinhado) sao recalculados dos arquivos de resultado e conferidos, com o trecho exato do texto, na tolerancia do ultimo digito;
 (2) todo numero do v9 que NAO esta no v7 (cec/cec2027_paper.tex, auditado por analysis/audit_cec_claims*.py) e NAO esta na lista do nivel (1) e' listado para conferencia manual (aviso, nao falha).
Uso: python -m analysis.audit_cec_v9
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sstats

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results"
V9 = (ROOT / "cec" / "cec2027_v9.tex").read_text(encoding="utf-8")
V7 = (ROOT / "cec" / "cec2027_paper.tex").read_text(encoding="utf-8")


def strip(t):
    t = "\n".join(l for l in t.split("\n") if not l.lstrip().startswith("%"))
    t = re.sub(r"\\input\{[^}]*\}", " ", t)
    return t


TEX9 = strip(V9)
CHECKS = []
SHOWN = set()


def chk(label, snippet, got, shown, tol):
    for s in re.findall(r"\d+(?:\.\d+)?", snippet):
        SHOWN.add(s)
    CHECKS.append((label, snippet, float(got), float(shown), float(tol)))


def sp(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    return float(sstats.spearmanr(a[ok], b[ok]).statistic)


def main():
    E = pd.read_csv(R / "entrada286_estimators.csv")
    g = lambda est: E[(E.conjunto == "69 CEC") & (E.estimador == est)].iloc[0]
    r = g("razao_de_somas"); f = g("fieller_sobre_totais_por_cluster"); sl = g("inclinacao_pela_origem"); pr = g("premio_offline_medio_pp")
    mc = g([k for k in E.estimador if k.startswith("captura_por_celula")][0])
    chk("captura", r"captures $0.157$ of the validated gain", r.estimativa, 0.157, 0.0006)
    chk("IC cluster", r"cluster bootstrap $0.137$--$0.189$", r.lo, 0.137, 0.0006); chk("IC cluster hi", r"cluster bootstrap $0.137$--$0.189$", r.hi, 0.189, 0.0006)
    chk("Fieller", r"Fieller $0.136$--$0.192$", f.lo, 0.136, 0.0006); chk("Fieller hi", r"Fieller $0.136$--$0.192$", f.hi, 0.192, 0.0006)
    C = pd.read_csv(R / "entrada286_cells.csv")
    C69 = C[C.coll != "tsp"]
    byc = {k: x.g_rt.sum() / x.g_val.sum() for k, x in C69.groupby("coll")}
    for k, shown in (("sintetico", 0.06), ("padrao", 0.16), ("familias", 0.17), ("publicado", 0.28)):
        chk(f"captura {k}", r"$0.06$, $0.16$, $0.17$ and $0.28$", byc[k], shown, 0.0056)
    chk("premio", r"offline premium is $0.55$ points ($0.29$--$0.83$)", pr.estimativa, 0.55, 0.006); chk("premio lo", r"($0.29$--$0.83$)", pr.lo, 0.29, 0.006); chk("premio hi", r"($0.29$--$0.83$)", pr.hi, 0.83, 0.006)
    CP = pd.read_csv(R / "entrada286_coupling.csv"); c = CP[(CP.conjunto == "69 CEC") & (CP.escopo == "todas")].iloc[0]
    chk("Spearman", r"rank correlation $0.78$, $0.77$ with disjoint halves", c.S_completo, 0.78, 0.006); chk("Spearman desacoplado", r"rank correlation $0.78$, $0.77$ with disjoint halves", c.S_desacoplado_meio, 0.77, 0.006)
    RU = pd.read_csv(R / "entrada286_rules.csv"); ru = RU[(RU.conjunto == "69 CEC") & np.isclose(RU.margem, 0.05)].iloc[0]
    chk("celulas alem da margem (estrita)", r"beyond the margin in $20$ of the $69$ cells", ru.rt_alem_estrita, 20, 0)
    chk("validada bate em 59", r"beats it in $59$ of $69$ cells ($45$ beyond the margin)", C69.b_conf.sum(), 59, 0); chk("validada bate estrito 45", r"($45$ beyond the margin)", ru.val_bate_rt_estrita, 45, 0)
    P = pd.read_csv(R / "entrada286_pools.csv"); S = pd.read_csv(R / "entrada286b_pool_sensitivity.csv")
    chk("pool acao unica", r"($-0.07$ points)", P[(P.espaco == "S5") & (P.metodo == "pool")].ganho_pp.iloc[0], -0.07, 0.006)
    chk("pool retrospectivo", r"($-0.06$)", S[(S.espaco == "S5") & S.criterio.str.startswith("c3") & (S.metrica == "pool")].ganho_pp.iloc[0], -0.06, 0.006)
    chk("rotulo da classe", r"the class label ($+0.16$)", P[(P.espaco == "S5") & (P.metodo == "val_vs_pool")].ganho_pp.iloc[0], 0.16, 0.006)
    # ---- DE
    G = pd.read_csv(R / "entrada289_cells.csv").set_index("fun")
    for fun, v in ((8, 8.4), (9, 7.1), (21, 3.4), (18, 3.1), (10, 2.1), (17, 1.8), (12, 1.3), (7, 1.2)):
        chk(f"ganho validada f{fun}", r"$8.4$, $7.1$, $3.4$, $3.1$, $2.1$, $1.8$, $1.3$ and $1.2$ decades", G.loc[fun, "gain_val"], v, 0.051)
    hi = G[G.gain_val >= 0.1]
    chk("mediana", r"median $1.95$", hi.gain_val.median(), 1.95, 0.006)
    chk("spread max", r"differ by up to $9.2$ decades", G.spread.max(), 9.2, 0.051)
    L = pd.read_csv(R / "entrada289c_learners.csv").set_index("aprendiz")
    chk("mediana de ganho max", r"($-0.11$ to $-0.60$ decades)", L.mediana_ganho.max(), -0.11, 0.006); chk("mediana de ganho min", r"($-0.11$ to $-0.60$ decades)", L.mediana_ganho.min(), -0.60, 0.006)
    chk("funcoes negativas min", r"in $15$ to $20$ functions", L.funcoes_ganho_negativo.min(), 15, 0); chk("funcoes negativas max", r"in $15$ to $20$ functions", L.funcoes_ganho_negativo.max(), 20, 0)
    chk("postos sinalizados", r"($p<0.03$)", L.p_postos_sinalizados.max(), 0.0277, 0.003)
    chk("UCB1 mais de uma decada", r"in $9$ and $10$ functions", L.loc["ucb", "pior_que_aleatorio_em_mais_de_1_decada"], 9, 0); chk("AP mais de uma decada", r"in $9$ and $10$ functions", L.loc["ap", "pior_que_aleatorio_em_mais_de_1_decada"], 10, 0)
    # ---- credito alinhado
    S1 = pd.read_csv(R / "entrada291_summary.csv").set_index(["credito", "aprendiz"])
    chk("ql_rt log", r"end at parity ($0.00$, $0.00$, $-0.03$ decades)", S1.loc[("log_incumbent", "ql_rt"), "mediana_ganho"], 0.0, 0.006); chk("pg log", r"end at parity ($0.00$, $0.00$, $-0.03$ decades)", S1.loc[("log_incumbent", "pg"), "mediana_ganho"], 0.0, 0.006)
    chk("ql_std log", r"end at parity ($0.00$, $0.00$, $-0.03$ decades)", S1.loc[("log_incumbent", "ql_std"), "mediana_ganho"], -0.03, 0.006)
    chk("captura maxima log", r"(capture at most $0.007$)", S1.loc["log_incumbent"].mediana_captura.max(), 0.007, 0.0006)
    pw = S1.loc["log_incumbent"].loc[["ucb", "pm", "ap"]].p_postos.max()
    chk("p dos piores", r"($p\le0.018$)", pw, 0.018, 0.0006)
    txt = (R / "entrada291_credit.txt").read_text(encoding="utf-8")
    m = re.search(r"sucesso ([\d.]+); log_incumbent ([\d.]+); rel_incumbent ([\d.]+)", txt)
    chk("fracao credito alinhado = validada (4 de 24)", r"in $4$ of $24$ functions", float(m.group(2)) * 24, 4, 0.01)
    # ---- mecanismos
    O = pd.concat([pd.read_csv(f) for f in sorted((R).glob("order288_*.csv"))], ignore_index=True)
    OC = pd.read_csv(R / "entrada288_cells.csv"); c0, c1 = OC[OC.tie == 0], OC[OC.tie == 1]
    chk("celulas com efeito de ordem", r"in $17$ of $19$ cells for the standard learner and none with random ties", (c0.p < 0.05).sum(), 17, 0); chk("sem efeito com desempate aleatorio", r"in $17$ of $19$ cells for the standard learner and none with random ties", (c1.p < 0.05).sum(), 0, 0)
    chk("linha zerada", r"With a sparse reward $72\%$ of the decisions are taken in a zero row", O[O.tie == 0].share_zero.mean() * 100, 72, 0.5)
    chk("cota", r"the bound averages $0.631$ against an observed share of $0.751$", O[O.tie == 0].bound.mean(), 0.631, 0.0006); chk("participacao", r"observed share of $0.751$", O[O.tie == 0].share_first.mean(), 0.751, 0.0006)
    chk("84%", r"(it explains $84\%$ of the lock-in)", O[O.tie == 0].bound.mean() / O[O.tie == 0].share_first.mean() * 100, 84, 0.6); chk("1/K", r"the share is $0.2003=1/K$", O[O.tie == 1].share_first.mean(), 0.2003, 0.00006)
    chk("execucoes", r"in $27{,}360$ runs", len(O), 27360, 0)
    D = pd.read_csv(R / "entrada287_cells.csv"); M = D[D.g_val >= 0.05]
    chk("positivas por acao por execucao", r"the median is $0.58$ positive rewards per action per run ($5.3$ per run", D.pos_per_arm_run.median(), 0.58, 0.006); chk("positivas por execucao", r"($5.3$ per run", D.pos_per_run.median(), 5.3, 0.06)
    chk("bandido superestima", r"overstates the gain of a fixed action $5.75$ times", (1000 * D.delta_cf / D.g_val)[(D.g_val >= 0.05) & (D.delta_cf > 0)].median(), 5.75, 0.006)
    byc2 = {k: (1000 * x.delta_cf / x.g_val)[(x.g_val >= 0.05) & (x.delta_cf > 0)].median() for k, x in D.groupby("coll")}
    chk("execucoes de controle aleatorio", r"fitted to $34{,}500$ logged runs", len(D) * 500, 34500, 0)
    chk("Spearman L", r"(rank correlations $-0.24$ and $-0.17$", sp(M.L, M.kap_rt), -0.24, 0.006); chk("Spearman kappa_ws", r"(rank correlations $-0.24$ and $-0.17$", sp(M.kappa_ws, M.kap_rt), -0.17, 0.006)
    H = pd.read_csv(R / "entrada290_cells.csv"); piv = H.pivot(index="type", columns="T", values="pos_per_arm_run")
    chk("sucessos x horizonte", r"multiplies the successes per action only by $3.1$", (piv[16000] / piv[1000]).median(), 3.1, 0.06)
    AL = pd.read_csv(R / "entrada289c_alignment.csv")
    chk("sucesso maximo = validada", r"validated one in only $5$ of $24$ functions", AL.coincidem.sum(), 5, 0)
    chk("UCB1 na validada", r"UCB1 puts $17.9\%$ of its decisions on the validated action", AL.ucb_na_val.mean() * 100, 17.9, 0.06)
    SM = pd.read_csv(R / "entrada289_summary.csv", index_col=0)
    chk("captura de recompensa do ql_rt", r"is $+0.19$ in the reward but $-0.18$ in the error", SM.loc["ql_rt", "mediana_captura_recompensa"], 0.19, 0.006); chk("captura de erro do ql_rt", r"$-0.18$ in the error", SM.loc["ql_rt", "mediana_captura"], -0.18, 0.006)
    chk("participacao da acao 0 no ql_std (DE)", r"($0.63$ of the decisions on the first action in DE)", G.u0_qlstd.mean(), 0.63, 0.006)
    # ---- laboratorio LeadingOnes (Entradas 292, 292b, 292c)
    EX = pd.concat([pd.read_csv(R / "entrada292_lo_exact.csv"), pd.read_csv(R / "entrada292b_lo_exact.csv")]).set_index("cell")
    LT = pd.read_csv(R / "entrada292_table.csv"); LS = pd.read_csv(R / "entrada292b_series.csv"); LP = pd.read_csv(R / "entrada292c_premium.csv")
    lg = lambda df, c, m, col: float(df[(df.cell == c) & (df.method == m)][col].iloc[0])
    LEARN = ["rg", "grg_def", "grg_tuned"] + [f + s for f in ["ql_std", "ql_rt", "ucb", "pg", "pm", "ap", "etc", "swucb"] for s in ("_def", "_tuned")]
    TUNED = ["grg_tuned", "ql_std_tuned", "ql_rt_tuned", "ucb_tuned", "pg_tuned", "pm_tuned", "ap_tuned", "etc_tuned", "swucb_tuned"]
    best_single = lambda c: max(EX.loc[c, "fixed0"], EX.loc[c, "fixed1"])

    def pair(c, a, b):
        z = np.load(R / f"entrada292_lo_runs_{c}.npz"); d = z[a].astype(np.float64) - z[b].astype(np.float64)
        return d.mean(), 1.645 * d.std(ddof=1) / np.sqrt(len(d))

    e = EX.loc["H40"]
    chk("lab exato aleatorio", r"$82.5$ for random choice", e.rand, 82.5, 0.05); chk("lab exato RLS1", r"$80.0$ for RLS$_1$", e.fixed0, 80.0, 0.05); chk("lab exato RLS2", r"$79.5$ for RLS$_2$", e.fixed1, 79.5, 0.05)
    chk("lab exato mistura", r"$82.6$ for the best mixture", e.mix, 82.6, 0.05); chk("lab exato cronograma", r"$91.8$ for the best schedule", e.sched, 91.8, 0.05); chk("lab exato otimo", r"$92.2$ for the optimum", e.dyn_class, 92.2, 0.05)
    chk("lab acao unica abaixo do aleatorio", r"the best single action is $2.5$ points", e.rand - best_single("H40"), 2.5, 0.05); chk("lab folga", r"the headroom is $9.6$ points", e.dyn_class - e.rand, 9.6, 0.0501)
    GG = pd.read_csv(R / "entrada289_cells.csv").set_index("fun")
    chk("sucessos min", r"$177$ to $12{,}910$ successes", GG.succ_per_arm_run.min(), 177, 0.5); chk("sucessos max", r"$177$ to $12{,}910$ successes", GG.succ_per_arm_run.max(), 12910, 1)
    cs = lambda c, m: (lg(LT, c, m, "mean") - best_single(c)) / (EX.loc[c, "dyn_class"] - best_single(c))
    ec = lambda c: (EX.loc[c, "sched"] - best_single(c)) / (EX.loc[c, "dyn_class"] - best_single(c))
    chk("lab cronograma H40", r"reaches $0.977$ ($n=100$)", cs("H40", "sched_val"), 0.977, 0.0006); chk("lab cronograma N200", r"and $0.982$ ($n=200$)", cs("N200", "sched_val"), 0.982, 0.0006)
    chk("lab exato H40", r"against $0.970$ and $0.984$ exactly", ec("H40"), 0.970, 0.0006); chk("lab exato N200", r"against $0.970$ and $0.984$ exactly", ec("N200"), 0.984, 0.0006)
    chk("lab RG", r"($-0.03$ points)", lg(LT, "H40", "rg", "gain_vs_rand"), -0.03, 0.006)
    chk("lab AP", r"AP and PM $+2.5$ ($0.26$ of the headroom)", lg(LT, "H40", "ap_tuned", "gain_vs_rand"), 2.5, 0.05); chk("lab PM captura", r"($0.26$ of the headroom)", lg(LT, "H40", "pm_def", "cap_rand"), 0.26, 0.006)
    chk("lab QL rt", r"Q-Learning $+1.9$ to $+2.2$", lg(LT, "H40", "ql_rt_def", "gain_vs_rand"), 1.9, 0.05); chk("lab QL std", r"Q-Learning $+1.9$ to $+2.2$", lg(LT, "H40", "ql_std_def", "gain_vs_rand"), 2.2, 0.05)
    chk("lab GRG", r"GRG with its period tuned $+1.2$", lg(LT, "H40", "grg_tuned", "gain_vs_rand"), 1.2, 0.05)
    chk("lab GRG sobre a acao", r"by $+3.8$ (GRG)", lg(LT, "H40", "grg_tuned", "gain_vs_rand") - lg(LT, "H40", "static_val", "gain_vs_rand"), 3.8, 0.05)
    chk("lab AP sobre a acao N200", r"to $+6.0$ (AP at $n=200$)", lg(LT, "N200", "ap_tuned", "gain_vs_rand") - lg(LT, "N200", "static_val", "gain_vs_rand"), 6.0, 0.05)
    chk("lab cronograma ganho", r"gains $+9.3$ ($0.97$)", lg(LT, "H40", "sched_val", "gain_vs_rand"), 9.3, 0.05); chk("lab cronograma captura", r"gains $+9.3$ ($0.97$)", lg(LT, "H40", "sched_val", "cap_rand"), 0.97, 0.006)
    d, h = pair("H40", "sched_val", "ap_tuned")
    chk("lab premio H40", r"beats the best learner by $6.8$ points", d, 6.8, 0.05); chk("lab premio H40 IC", r"(paired interval $\pm0.13$)", h, 0.13, 0.006)
    chk("lab teto", r"from $0.9$ points at the ceiling", lg(LT, "H60", "sched_val", "mean") - max(lg(LT, "H60", m, "mean") for m in LEARN), 0.9, 0.05)
    chk("lab N200", r"to $7.0$ at $n=200$", pair("N200", "sched_val", "ap_tuned")[0], 7.0, 0.05)
    chk("lab sem folga", r"no learner captures more than $0.24$ of the static gain", max(lg(LT, "H10", m, "cap_static") for m in LEARN), 0.24, 0.006)
    chk("lab teto ganho", r"no learner gains more than $0.9$ points", max(lg(LT, "H60", m, "gain_vs_rand") for m in LEARN), 0.9, 0.05); chk("lab teto folga", r"an exact headroom of $1.9$", EX.loc["H60", "dyn_class"] - EX.loc["H60", "rand"], 1.9, 0.05)
    chk("lab proxy max", r"($-0.3$ to $-6.4$,", max(lg(LT, "P25", m, "gain_vs_rand") for m in TUNED), -0.3, 0.05); chk("lab proxy min", r"($-0.3$ to $-6.4$,", min(lg(LT, "P25", m, "gain_vs_rand") for m in TUNED), -6.4, 0.05)
    al = [lg(LT, "H25", m, "gain_vs_rand") for m in TUNED if m != "etc_tuned"]
    chk("lab alinhado min", r"against $0.0$ to $+1.3$ with the aligned credit for all but ETC", min(al), 0.0, 0.05); chk("lab alinhado max", r"against $0.0$ to $+1.3$ with the aligned credit for all but ETC", max(al), 1.3, 0.05)
    hom = ["H40", "N200", "H400", "H800"]; het = ["X40", "XN200", "X400", "X800"]
    bestl = lambda c: max(lg(LS, c, m, "cap_rand") for m in ("pm_def", "pm_tuned", "ap_def", "ap_tuned"))
    chk("lab captura melhor n=100", r"rises from $0.27$ to $0.47$", bestl("H40"), 0.27, 0.006); chk("lab captura melhor n=800", r"rises from $0.27$ to $0.47$", bestl("H800"), 0.47, 0.006)
    chk("lab captura GRG n=100", r"GRG from $0.14$ to $0.31$", lg(LS, "H40", "grg_tuned", "cap_rand"), 0.14, 0.006); chk("lab captura GRG n=800", r"GRG from $0.14$ to $0.31$", lg(LS, "H800", "grg_tuned", "cap_rand"), 0.31, 0.006)
    scs = [lg(LS, c, "sched_val", "cap_rand") for c in hom]
    chk("lab cronograma min", r"stays at $0.97$--$1.00$", min(scs), 0.97, 0.006); chk("lab cronograma max", r"stays at $0.97$--$1.00$", max(scs), 1.00, 0.006)
    chk("lab ETC estatica", r"ETC recovers $0.82$ ($0.95$ tuned)", lg(LT, "S40", "etc_def", "cap_static"), 0.82, 0.006); chk("lab ETC ajustado", r"($0.95$ tuned)", lg(LT, "S40", "etc_tuned", "cap_static"), 0.95, 0.006)
    chk("lab ETC abaixo", r"ends $2.8$ points below random choice", -lg(LT, "H40", "etc_tuned", "gain_vs_rand"), 2.8, 0.05)
    chk("lab oraculo informado", r"is $3.3$ points above the best class-level schedule", EX.loc["X40", "dyn_informed"] - EX.loc["X40", "sched"], 3.3, 0.05)
    shc = [lg(LS, c, "sched_val", "cap_rand") for c in het] + [float(LP[LP.cell == "X1600"].sched_capture.iloc[0])]
    chk("lab cronograma HET min", r"captures $0.68$--$0.71$ of the informed headroom", min(shc), 0.68, 0.006); chk("lab cronograma HET max", r"captures $0.68$--$0.71$ of the informed headroom", max(shc), 0.71, 0.006)
    for c, v in zip(het, (0.44, 0.48, 0.52, 0.64)):
        chk(f"lab AP HET {c}", r"(AP $0.44$, $0.48$, $0.52$, $0.64$ for $n=100$ to $800$)", lg(LS, c, "ap_tuned", "cap_rand"), v, 0.006)
    prem = {c: LP[(LP.cell == c) & (LP.learner == "ap_def")].iloc[0] for c in het + ["X1600"]}
    for c, v in zip(het, (2.95, 2.55, 1.89, 0.60)):
        chk(f"lab premio AP {c}", r"falls $+2.95$, $+2.55$, $+1.89$, $+0.60$ points", prem[c].premium, v, 0.006)
    hw = [prem[c].half_ci90 for c in het]
    chk("lab meia largura min", r"(90\% half-widths $0.11$--$0.18$)", min(hw), 0.11, 0.006); chk("lab meia largura max", r"(90\% half-widths $0.11$--$0.18$)", max(hw), 0.18, 0.006)
    chk("lab quatro quintos", r"removes four fifths of the premium", 1 - prem["X800"].premium / prem["X40"].premium, 0.8, 0.01)
    g16 = LP[(LP.cell == "X1600") & (LP.learner == "grg_tuned")].iloc[0]
    chk("lab premio AP 1600", r"the premium is $+1.05\pm0.19$ for AP", prem["X1600"].premium, 1.05, 0.006); chk("lab premio AP 1600 IC", r"$+1.05\pm0.19$ for AP", prem["X1600"].half_ci90, 0.19, 0.006)
    chk("lab premio GRG 1600", r"$+1.22\pm0.18$ for GRG", g16.premium, 1.22, 0.006); chk("lab premio GRG 1600 IC", r"$+1.22\pm0.18$ for GRG", g16.half_ci90, 0.18, 0.006)
    for c, v in zip(het + ["X1600"], (0.24, 0.30, 0.32, 0.51, 0.59)):
        chk(f"lab captura GRG HET {c}", r"($0.24$, $0.30$, $0.32$, $0.51$, $0.59$)", float(LP[(LP.cell == c) & (LP.learner == "grg_tuned")].capture.iloc[0]), v, 0.006)
    chk("lab deslocamento SQ05", r"the transferred schedule is $5.4$ points below the optimum", EX.loc["SQ05", "dyn_class"] - lg(LS, "SQ05", "x_sched", "mean"), 5.4, 0.05)
    chk("lab deslocamento SQ2", r"is $16.6$ points below random choice", -lg(LS, "SQ2", "x_static", "gain_vs_rand"), 16.6, 0.05)
    SCH = pd.read_csv(R / "entrada238_sched_pooled.csv").set_index("host")
    chk("cronograma de 3 fases no R||Cmax", r"loses $0.17$ points on R$||\Cmax$", -SCH.loc["ur", "test_adv_pct"], 0.17, 0.006)
    chk("cronograma de 3 fases no P||Cmax (empate)", r"ties the validated action on P$||\Cmax$", abs(SCH.loc["pc", "test_adv_pct"]), 0.0, 0.006)
    # tabela de respostas e resumo
    chk("tab folga", r"headroom $9.6$ over random ($12$ over the best action)", e.dyn_class - e.rand, 9.6, 0.0501); chk("tab folga acao", r"($12$ over the best action)", e.dyn_class - best_single("H40"), 12, 0.5)
    gains_cap = [lg(LT, c, m, "cap_rand") for c in ("H40", "N200") for m in ("grg_tuned", "ql_std_def", "ql_rt_def", "pm_def", "ap_tuned")]
    chk("tab captura min", r"the learners that gain capture $14$--$33\%$", min(gains_cap) * 100, 14, 0.6); chk("tab captura max", r"the learners that gain capture $14$--$33\%$", max(gains_cap) * 100, 33, 0.6)
    chk("tab hetero min", r"(the best, $44$--$64\%$ with hidden heterogeneity)", lg(LS, "X40", "ap_tuned", "cap_rand") * 100, 44, 0.6); chk("tab hetero max", r"(the best, $44$--$64\%$ with hidden heterogeneity)", lg(LS, "X800", "ap_tuned", "cap_rand") * 100, 64, 0.6)
    chk("tab cronograma min", r"a validated schedule $97$--$100\%$", min(scs) * 100, 97, 0.6); chk("tab cronograma max", r"a validated schedule $97$--$100\%$", max(scs) * 100, 100, 0.6)
    pp = [pair(c, "sched_val", "ap_tuned")[0] for c in hom]
    chk("tab premio min", r"beats every learner by $6.6$--$7.0$", min(pp), 6.6, 0.05); chk("tab premio max", r"beats every learner by $6.6$--$7.0$", max(pp), 7.0, 0.05)
    chk("tab abstract premio", r"the paired gap falls from $2.9$ to $1.0$ as $n$ grows from $100$ to $1600$", prem["X40"].premium, 2.9, 0.0501); chk("tab abstract premio 1600", r"falls from $2.9$ to $1.0$", prem["X1600"].premium, 1.0, 0.0501)
    chk("resumo ganho", r"gain up to $3.6$ points over random choice and $6.0$ over the validated action", lg(LT, "N200", "ap_tuned", "gain_vs_rand"), 3.6, 0.05)
    chk("resumo ganho acao", r"and $6.0$ over the validated action", lg(LT, "N200", "ap_tuned", "gain_vs_rand") - lg(LT, "N200", "static_val", "gain_vs_rand"), 6.0, 0.05)
    # ---- DE: escada de politicas e aprendizes ajustados por funcao (Entrada 293)
    from experiment.run_cycle58_de_entrada293 import ladder_specs, learner_specs
    G3 = pd.read_csv(R / "entrada293_gains.csv", index_col=0)
    FAM3 = ["ql_rt", "ucb", "pg", "pm", "ap", "ql_rt_rel", "ucb_rel", "pg_rel", "pm_rel", "ap_rel", "grg_success", "grg_rel", "swucb_success", "swucb_rel"]
    wp = lambda x: float(sstats.wilcoxon(x).pvalue)
    no89 = ~G3.index.isin([8, 9])
    vs = G3["validated_single"]
    dm3 = G3["mix_val"] - vs
    ds3 = G3["sched_val"] - vs
    chk("DE media da acao validada", r"its mean gain is $+1.14$ decades", vs.mean(), 1.14, 0.0051)
    chk("DE media sem Rosenbrock", r"($+0.54$ without them)", vs[no89].mean(), 0.54, 0.0051)
    chk("DE funcoes em que a validada perde", r"in $5$ functions it loses at least $0.1$ decade", int((vs <= -0.1).sum()), 5, 0)
    chk("DE candidatos", r"the best of $28$ candidates", len(ladder_specs([0, 1, 2])), 28, 0)
    chk("DE media da mistura", r"the mean gains are $+1.45$ and $+1.47$ decades", G3["mix_val"].mean(), 1.45, 0.0051)
    chk("DE media do cronograma", r"the mean gains are $+1.45$ and $+1.47$ decades", G3["sched_val"].mean(), 1.47, 0.0051)
    chk("DE diferenca da mistura", r"are $+0.31$ and $+0.32$", dm3.mean(), 0.31, 0.0051)
    chk("DE diferenca do cronograma", r"are $+0.31$ and $+0.32$", ds3.mean(), 0.32, 0.0051)
    chk("DE p da mistura", r"(signed-rank $p=0.010$ and $0.013$", wp(dm3), 0.010, 0.0006)
    chk("DE p do cronograma", r"(signed-rank $p=0.010$ and $0.013$", wp(ds3), 0.013, 0.0006)
    chk("DE mediana da diferenca", r"median difference $0.00$)", max(abs(dm3.median()), abs(ds3.median())), 0.0, 0.0051)
    chk("DE cronograma a frente", r"The schedule is ahead by at least $0.1$ decade in $9$ functions and behind in none", int((ds3 >= 0.1).sum()), 9, 0)
    chk("DE cronograma atras", r"and behind in none (the mixture", int((ds3 <= -0.1).sum()), 0, 0)
    chk("DE mistura a frente", r"(the mixture in $10$ and behind in $1$)", int((dm3 >= 0.1).sum()), 10, 0)
    chk("DE mistura atras", r"(the mixture in $10$ and behind in $1$)", int((dm3 <= -0.1).sum()), 1, 0)
    chk("DE maior diferenca do cronograma", r"by $1.78$ decades at most (function $16$)", ds3.max(), 1.78, 0.0051)
    chk("DE funcao da maior diferenca", r"by $1.78$ decades at most (function $16$)", int(ds3.idxmax()), 16, 0)
    ps = G3["pooled_single"]
    chk("DE media da acao agrupada", r"gains $+0.67$ on average", ps.mean(), 0.67, 0.0051)
    chk("DE agrupada sem Rosenbrock", r"($+0.03$ without them; it gains at least $0.1$ decade in $8$ functions and loses as much in $11$)", ps[no89].mean(), 0.03, 0.0051)
    chk("DE agrupada ganha em", r"in $8$ functions and loses as much in $11$)", int((ps >= 0.1).sum()), 8, 0)
    chk("DE agrupada perde em", r"in $8$ functions and loses as much in $11$)", int((ps <= -0.1).sum()), 11, 0)
    lab3 = vs - ps
    chk("DE valor do rotulo", r"the label is worth $+0.47$ decades on average", lab3.mean(), 0.47, 0.0051)
    chk("DE rotulo a favor", r"(a gain of at least $0.1$ decade in $13$ functions and a loss in none)", int((lab3 >= 0.1).sum()), 13, 0)
    chk("DE rotulo contra", r"(a gain of at least $0.1$ decade in $13$ functions and a loss in none)", int((lab3 <= -0.1).sum()), 0, 0)
    spec_n = [len(v) for v in learner_specs().values()]
    chk("DE grade min", r"from a grid of $3$ to $8$ points", min(spec_n), 3, 0); chk("DE grade max", r"from a grid of $3$ to $8$ points", max(spec_n), 8, 0)
    mm = G3[FAM3].mean()
    chk("DE nenhum aprendiz ajustado ganha", r"None gains over random choice", float(mm.max() < 0), 1, 0)
    chk("DE maior media de aprendiz", r"the mean gain runs from $-0.05$ (policy gradient, aligned credit)", mm.max(), -0.05, 0.0051)
    chk("DE aprendiz da maior media", r"the mean gain runs from $-0.05$ (policy gradient, aligned credit)", float(mm.idxmax() == "pg_rel"), 1, 0)
    chk("DE menor media de aprendiz", r"to $-1.50$ (AP, success rate)", mm.min(), -1.50, 0.0051)
    chk("DE aprendiz da menor media", r"to $-1.50$ (AP, success rate)", float(mm.idxmin() == "ap"), 1, 0)
    pz = pd.Series({k: wp(G3[k]) for k in FAM3})
    chk("DE aprendizes sem diferenca de zero", r"six learners are not distinguishable from zero", int((pz >= 0.05).sum()), 6, 0)
    chk("DE p minimo dos sem diferenca", r"(signed-rank $p>0.13$)", pz[pz >= 0.05].min(), 0.136, 0.0006)
    chk("DE aprendizes piores que zero", r"eight are worse ($p<0.05$)", int((pz < 0.05).sum()), 8, 0)
    chk("DE p maximo dos piores", r"eight are worse ($p<0.05$)", pz[pz < 0.05].max(), 0.042, 0.0006)
    dv = pd.DataFrame({k: vs - G3[k] for k in FAM3})
    chk("DE vantagem minima da validada", r"by $1.2$ to $2.6$ decades ($p<0.06$)", dv.mean().min(), 1.2, 0.051); chk("DE vantagem maxima da validada", r"by $1.2$ to $2.6$ decades ($p<0.06$)", dv.mean().max(), 2.6, 0.051)
    pv = pd.Series({k: wp(-dv[k]) for k in FAM3})
    chk("DE p maximo da vantagem", r"by $1.2$ to $2.6$ decades ($p<0.06$)", pv.max(), 0.058, 0.0006)
    chk("DE p maximo da vantagem abaixo de 0,06", r"($p<0.06$)", float(pv.max() < 0.06), 1, 0)
    ah = (dv >= 0.1).sum(); bh = (dv <= -0.1).sum()
    chk("DE funcoes a frente (validada) min", r"in $9$ to $19$ functions against $1$ to $6$", ah.min(), 9, 0); chk("DE funcoes a frente (validada) max", r"in $9$ to $19$ functions against $1$ to $6$", ah.max(), 19, 0)
    chk("DE funcoes a frente (aprendiz) min", r"against $1$ to $6$ where the learner is ahead", bh.min(), 1, 0); chk("DE funcoes a frente (aprendiz) max", r"against $1$ to $6$ where the learner is ahead", bh.max(), 6, 0)
    pairs3 = [("ql_rt", "ql_rt_rel"), ("ucb", "ucb_rel"), ("pg", "pg_rel"), ("pm", "pm_rel"), ("ap", "ap_rel"), ("grg_success", "grg_rel"), ("swucb_success", "swucb_rel")]
    chk("DE credito alinhado melhora a media", r"raises the mean in six of the seven families", sum(G3[b].mean() > G3[a].mean() for a, b in pairs3), 6, 0)
    chk("DE credito alinhado nao melhora o PM", r"(not in PM)", float(G3["pm_rel"].mean() < G3["pm"].mean()), 1, 0)
    rel12 = [k for k in FAM3 if k.endswith("_rel") and G3.loc[12, k] > G3.loc[12, "validated_single"]]
    chk("DE funcao 12: aprendizes acima da validada", r"five learners with the aligned credit gain $1.8$ to $2.3$ decades", len(rel12), 5, 0)
    chk("DE funcao 12: menor ganho", r"gain $1.8$ to $2.3$ decades", min(G3.loc[12, k] for k in rel12), 1.8, 0.051); chk("DE funcao 12: maior ganho", r"gain $1.8$ to $2.3$ decades", max(G3.loc[12, k] for k in rel12), 2.3, 0.051)
    chk("DE funcao 12: validada", r"more than the validated strategy ($1.3$)", G3.loc[12, "validated_single"], 1.3, 0.051); chk("DE funcao 12: cronograma", r"close to the validated schedule ($2.4$)", G3.loc[12, "sched_val"], 2.4, 0.051)
    chk("DE cronograma resumo", r"a validated mixture or schedule adds $0.3$ decades to the validated strategy", max(dm3.mean(), ds3.mean()) - 0.0, 0.3, 0.051)
    chk("DE cronograma discussao", r"a validated schedule adds $0.3$ decades to the validated strategy, ahead in $9$ of $24$ functions", ds3.mean(), 0.3, 0.051)
    chk("DE tabela de respostas: ganho", r"gains $+1.14$ decades on average (up to $8.4$) and a validated mixture or schedule $+1.45$ and $+1.47$", vs.max(), 8.4, 0.051)
    chk("DE tabela de respostas: melhor aprendiz", r"(best $-0.05$; six at parity, eight worse)", mm.max(), -0.05, 0.0051)
    chk("DE tabela de respostas: vantagem", r"ahead of each by $1.2$--$2.6$", dv.mean().max(), 2.6, 0.051)
    # previsoes (as Entradas 286-291 nao gravaram CSV: 27 de 56, contadas no diario)
    ok = 27 + sum(int(pd.read_csv(R / f"entrada{n}_predictions.csv").ok.sum()) for n in ("292", "292b", "292c", "293"))
    tot = 56 + sum(len(pd.read_csv(R / f"entrada{n}_predictions.csv")) for n in ("292", "292b", "292c", "293"))
    chk("previsoes ok", r"$49$ of $95$ predictions of the last ten batteries", ok, 49, 0); chk("previsoes total", r"$49$ of $95$", tot, 95, 0)
    p293 = pd.read_csv(R / "entrada293_predictions.csv")
    chk("previsoes 293", r"$6$ of $9$ predictions", int(p293.ok.sum()), 6, 0); chk("previsoes 293 total", r"$6$ of $9$ predictions", len(p293), 9, 0)
    # ---- avaliacao
    bad = 0
    for label, snippet, got, shown, tol in CHECKS:
        in_tex = snippet in TEX9
        ok = in_tex and abs(got - shown) <= tol + 1e-12
        if not ok:
            bad += 1
            print(f"FALHA  {label}: {'trecho NAO esta no v9; ' if not in_tex else ''}calculado {got:.6g}, no texto {shown:.6g} (tolerancia {tol:g}) | {snippet[:70]}")
    print(f"{len(CHECKS) - bad}/{len(CHECKS)} verificacoes OK")
    # ---- nivel 2: numeros do v9 que nao estao no v7 nem na lista verificada
    toks9 = set(re.findall(r"\d+(?:\.\d+)?", re.sub(r"\\(?:ref|label|cite|includegraphics|bibliography\w*|usepackage|documentclass)\{[^}]*\}", " ", TEX9)))
    toks7 = set(re.findall(r"\d+(?:\.\d+)?", strip(V7)))
    pend = sorted(t for t in toks9 if t not in toks7 and t not in SHOWN and len(t) > 0)
    print(f"numeros do v9 fora do v7 e da lista verificada (conferir a mao; {len(pend)}): {' '.join(pend)}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
