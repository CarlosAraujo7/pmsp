"""
analysis/audit_cec_v11.py (rascunho v11 do artigo, 09/12/2026)
==============================================================
AUDITORIA NUMERICA do rascunho cec/cec2027_v11.tex (valor da informacao). Tres partes:
 (1) as verificacoes da auditoria do v10 (analysis/audit_cec_v10.py) rodadas contra o TEXTO DO v11: um trecho que nao esta mais no v11 conta como 'removido' (nao falha); um trecho presente com valor errado e' FALHA;
 (2) verificacoes NOVAS dos numeros do v11 que vem das Entradas 296 (sensibilidade da margem, Fisher), 300 (escada de informacao) e 301 (potencial de dois lados), recalculados dos arquivos de results/;
 (3) os numeros do v11 que nao estao no v10 nem nas listas verificadas sao listados para conferencia manual (aviso).
Uso: python -m analysis.audit_cec_v11
"""
from __future__ import annotations

import contextlib
import io
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results"
sys.path.insert(0, str(ROOT))
from analysis import audit_cec_v10 as A  # noqa: E402

V11 = (ROOT / "cec" / "cec2027_v11.tex").read_text(encoding="utf-8")
TEX11 = A.strip(V11)
NEW = []


def chk(label, snippet, got, shown, tol):
    NEW.append((label, snippet, float(got), float(shown), float(tol)))


def part1():
    A.TEX10 = TEX11
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.suppress(SystemExit):
        A.main()
    out = buf.getvalue().splitlines()
    removed = [l for l in out if l.startswith("FALHA") and "trecho NAO esta" in l]
    wrong = [l for l in out if l.startswith("FALHA") and "trecho NAO esta" not in l]
    present = len(A.CHECKS) - len(removed)
    print(f"(1) verificacoes do v10 contra o v11: {present - len(wrong)}/{present} presentes OK; {len(removed)} trechos removidos ou reescritos")
    for l in wrong:
        print("   " + l)
    return len(wrong), {s for s in A.SHOWN}


def part2():
    T = pd.read_csv(R / "entrada300_table.csv").set_index("cell")
    fix = json.loads((R / "entrada300_x400_schedule_fix.json").read_text())
    T.loc["X400", "sched_exact"] = fix["best_schedule"]
    E = pd.read_csv(R / "entrada300_predictions_eval.csv")
    cells = ["X10", "X25", "X40", "XN200", "X400"]
    col = lambda c: np.array([T.loc[x, c] for x in cells])
    sch = col("sched_exact")
    L = ["myopic_ideal", "thompson_ideal"]
    given = np.concatenate([col(l) - sch for l in L])
    chk("dados do processo sobre o cronograma min", r"beat the time schedule by $0.8$ to $2.3$ points", given.min(), 0.8, 0.051)
    chk("dados do processo sobre o cronograma max", r"beat the time schedule by $0.8$ to $2.3$ points", given.max(), 2.3, 0.051)
    best = np.maximum(col("myopic_ideal"), col("thompson_ideal"))
    chk("melhor aprendiz menos (t,i) max (resumo)", r"is within $0.23$ points of the best of them in all five cells", (best - col("ti")).max(), 0.23, 0.0051)
    layer = col("bstar") - col("ti")
    chk("camada so' em execucao min", r"the value that only in-run learning can add is $0.6$ to $1.2$ points", layer.min(), 0.6, 0.051)
    chk("camada so' em execucao max", r"the value that only in-run learning can add is $0.6$ to $1.2$ points", layer.max(), 1.2, 0.051)
    allL = ["myopic_ideal", "thompson_ideal", "ctx_ts", "ctx_eb", "ratio_ts"]
    cap = max(((T.loc[c, l] - T.loc[c, "ti"]) / (T.loc[c, "bstar"] - T.loc[c, "ti"])) for c in cells for l in allL)
    chk("captura maxima da camada (resumo: menos de um quarto)", r"no learner captures more than a quarter of it", float(cap < 0.25), 1, 0)
    rat = col("ratio_ts") - sch
    chk("tabelas aprendidas: dentro de um ponto", r"a learner that learns the process tables offline ends within a point of the schedule", float(np.abs(rat).max() < 1.0), 1, 0)
    gen = np.maximum(col("ctx_ts"), col("ctx_eb")) - sch
    chk("genericos ate' 5,5 abaixo", r"generic contextual learners up to $5.5$ points below it", -gen.min(), 5.5, 0.051)
    inf = col("informed") - sch
    chk("oraculo sobre o cronograma min", r"the oracle that knows $q$ is $2.9$ to $4.6$ points above the validated time schedule", inf.min(), 2.9, 0.051)
    chk("oraculo sobre o cronograma max", r"the oracle that knows $q$ is $2.9$ to $4.6$ points above the validated time schedule", inf.max(), 4.6, 0.051)
    chk("previsoes 300", r"($11$ of $12$ predictions held)", int(E.holds.sum()), 11, 0); chk("previsoes 300 total", r"($11$ of $12$ predictions held)", len(E), 12, 0)
    st = col("ti") - sch
    chk("estado min", r"the best offline policy of time and level gains $1.2$ to $2.5$ points over the schedule", st.min(), 1.2, 0.051)
    chk("estado max", r"the best offline policy of time and level gains $1.2$ to $2.5$ points over the schedule", st.max(), 2.5, 0.051)
    chk("historia min", r"the Bayes-optimal policy adds $0.6$ to $1.2$ points more", layer.min(), 0.6, 0.051); chk("historia max", r"the Bayes-optimal policy adds $0.6$ to $1.2$ points more", layer.max(), 1.2, 0.051)
    ic = col("informed") - col("bstar")
    chk("custo de informacao n=100 min", r"the remaining $1.1$--$1.3$ points at $n=100$, falling to $0.35$ at $n=400$", ic[:3].min(), 1.1, 0.051)
    chk("custo de informacao n=100 max", r"the remaining $1.1$--$1.3$ points at $n=100$, falling to $0.35$ at $n=400$", ic[:3].max(), 1.3, 0.051)
    chk("custo de informacao n=400", r"falling to $0.35$ at $n=400$", ic[4], 0.35, 0.0051)
    chk("aprendizes dados sobre o cronograma min (texto)", r"beat the schedule by $0.8$ to $2.3$ points, but they sit", given.min(), 0.8, 0.051)
    chk("melhor aprendiz menos (t,i) (texto)", r"the best of them is at most $0.23$ points above the offline $(t,i)$ policy in every cell", (best - col("ti")).max(), 0.23, 0.0051)
    chk("(t,i) a frente do Thompson em n=400", r"at $n=400$ the offline policy is $0.30$ points ahead of Thompson", T.loc["X400", "ti"] - T.loc["X400", "thompson_ideal"], 0.30, 0.0051)
    capm = (T.loc["X40", "myopic_ideal"] - T.loc["X40", "ti"]) / (T.loc["X40", "bstar"] - T.loc["X40", "ti"])
    chk("captura maxima (Bayes miope X40)", r"They capture at most $0.23$ (Bayes-myopic at $n=100$, $c=0.4$)", capm, 0.23, 0.0051)
    chk("captura maxima e' a do Bayes miope X40", r"They capture at most $0.23$ (Bayes-myopic at $n=100$, $c=0.4$)", float(abs(cap - capm) < 1e-12), 1, 0)
    capth = max((T.loc[c, "thompson_ideal"] - T.loc[c, "ti"]) / (T.loc[c, "bstar"] - T.loc[c, "ti"]) for c in cells)
    chk("Thompson nao captura nada", r"of the layer that only in-run learning can add, and Thompson none", float(capth <= 0.0), 1, 0)
    eth = (col("thompson_ideal") - sch) / (col("bstar") - sch)
    eti = (col("ti") - sch) / (col("bstar") - sch)
    chk("eficiencia Thompson min", r"Their efficiency against $B^*$ is $0.46$--$0.71$ for Thompson", eth.min(), 0.46, 0.0051); chk("eficiencia Thompson max", r"is $0.46$--$0.71$ for Thompson", eth.max(), 0.71, 0.0051)
    chk("eficiencia (t,i) min", r"and $0.55$--$0.81$ for the offline state-feedback policy", eti.min(), 0.55, 0.0051); chk("eficiencia (t,i) max", r"and $0.55$--$0.81$ for the offline state-feedback policy", eti.max(), 0.81, 0.0051)
    rt = col("thompson_ideal") - col("ratio_ts")
    chk("tabelas aprendidas abaixo das verdadeiras min", r"is $0.3$ to $1.6$ points below the one with the true tables", rt.min(), 0.3, 0.051); chk("max", r"is $0.3$ to $1.6$ points below the one with the true tables", rt.max(), 1.6, 0.051)
    chk("tabelas aprendidas contra o cronograma min", r"between $-0.1$ and $+0.8$ points from the schedule", rat.min(), -0.1, 0.051); chk("max", r"between $-0.1$ and $+0.8$ points from the schedule", rat.max(), 0.8, 0.051)
    chk("genericos min", r"the generic contextual learners are $0.6$ to $5.5$ points below the schedule", -gen.max(), 0.6, 0.051); chk("genericos max", r"the generic contextual learners are $0.6$ to $5.5$ points below the schedule", -gen.min(), 5.5, 0.051)
    lr = json.loads((R / "entrada300_learn_X400.json").read_text())["tune_runs"]; lr2 = json.loads((R / "entrada300_learn_X40.json").read_text())["tune_runs"]
    chk("execucoes de afinacao min", r"from $200$--$500$ tuning runs", lr, 200, 0); chk("execucoes de afinacao max", r"from $200$--$500$ tuning runs", lr2, 500, 0)
    # ---------------------------------------------------------------------------------------------------- 301
    P = pd.read_csv(R / "entrada301_per_function.csv").set_index("fun")
    E1 = pd.read_csv(R / "entrada301_predictions_eval.csv")
    chk("301 limite superior zero", r"this upper bound is zero in $13$ of the $24$ functions", int((P.phi_up <= 1e-12).sum()), 13, 0)
    chk("301 zero = piso", r"(the validated policy reaches the error floor)", float(((P.phi_up <= 1e-12) <= (P.V <= -7.999)).all()), 1, 0)
    chk("301 abaixo da margem", r"below the margin in $14$, and above it in $10$", int((P.phi_up <= 0.1).sum()), 14, 0); chk("301 acima", r"and above it in $10$", int((P.phi_up > 0.1).sum()), 10, 0)
    chk("301 media", r"(mean $0.30$ decades;", P.phi_up.mean(), 0.30, 0.0051)
    chk("301 f22", r"$2.35$ for Gallagher's $21$ peaks", P.loc[22, "phi_up"], 2.35, 0.0051); chk("301 f21", r"$1.65$ for its $101$ peaks", P.loc[21, "phi_up"], 1.65, 0.0051); chk("301 f16", r"$1.21$ for Weierstrass)", P.loc[16, "phi_up"], 1.21, 0.0051)
    chk("301 limite inferior", r"while the cross-fitted lower bound is below the margin in $23$", int((P.phi_lo < 0.1).sum()), 23, 0)
    chk("301 realimentacao dentro da margem", r"is within the margin of the validated policy in $23$ functions", int((P.sf_gain.abs() <= 0.1).sum()), 23, 0)
    chk("301 f16 atras", r"and $0.42$ decades behind it (interval $\pm0.50$) in Weierstrass", -P.loc[16, "sf_gain"], 0.42, 0.0051); chk("301 f16 IC", r"(interval $\pm0.50$)", P.loc[16, "sf_gain_hw90"], 0.50, 0.0051)
    pr = E1[E1.id != "P301-6"]
    chk("301 previsoes", r"($4$ of $5$ predictions held;", int(pr.holds.sum()), 4, 0); chk("301 previsoes total", r"($4$ of $5$ predictions held;", len(pr), 5, 0)
    chk("301 tabela: zero em 13", r"two-segment upper bound zero in $13$ functions, $>0.1$ in $10$ (multimodal)", int((P.phi_up <= 1e-12).sum()), 13, 0)
    chk("301 tabela: >0.1 em 10", r"$>0.1$ in $10$ (multimodal)", int((P.phi_up > 0.1).sum()), 10, 0)
    chk("301 tabela: 23 de 24", r"state-feedback policy within the margin of the validated policy in $23$ of $24$ functions", int((P.sf_gain.abs() <= 0.1).sum()), 23, 0)
    chk("301 resumo: zero em 13", r"is zero in $13$ of $24$ functions and above the margin in $10$", int((P.phi_up <= 1e-12).sum()), 13, 0)
    # ---------------------------------------------------------------------------------------------------- 296 (sensibilidade e Fisher; Entrada 299)
    H = pd.read_csv(R / "entrada257_empirical_decay.csv").set_index("space")
    sn = "R$||\\Cmax$ has a per-instance headroom of $0.43$--$1.60$ (cross-fitted) to $1.50$--$2.81$ (one seed) percentage points"
    chk("R||Cmax cv S5", sn, H.loc["S5", "cv_2mais2"], 0.43, 0.0051); chk("R||Cmax cv S15", sn, H.loc["S15", "cv_2mais2"], 1.60, 0.0051)
    chk("R||Cmax uma semente S5", sn, H.loc["S5", "um_semente"], 1.50, 0.0051); chk("R||Cmax uma semente S15", sn, H.loc["S15", "um_semente"], 2.81, 0.0051)
    from scipy.stats import fisher_exact
    C6 = pd.read_csv(R / "entrada296_cells.csv")
    prac = C6[C6.host.isin(["de_strategy", "de_pc", "sched"])]
    cnt = lambda k: int((prac.phi < k * prac.m).sum())
    chk("sem potencial x1", "In $73$ cells it stays below the margin ($71$ to $84$ when the margin is halved or doubled)", cnt(1), 73, 0)
    chk("sem potencial x0.5", "($71$ to $84$ when the margin is halved or doubled)", cnt(0.5), 71, 0)
    chk("sem potencial x2", "($71$ to $84$ when the margin is halved or doubled)", cnt(2), 84, 0)
    w, b = prac.phi >= prac.m, prac.net > prac.m
    chk("com potencial alem", "beyond the margin in $3$ of the $17$ cells with potential", int((w & b).sum()), 3, 0); chk("com potencial", "in $3$ of the $17$ cells with potential", int(w.sum()), 17, 0)
    chk("sem potencial alem", "and in $9$ of the $73$ without it (Fisher $p=0.69$)", int((~w & b).sum()), 9, 0)
    tab = [[int((w & b).sum()), int((w & ~b).sum())], [int((~w & b).sum()), int((~w & ~b).sum())]]
    chk("Fisher", "(Fisher $p=0.69$)", fisher_exact(tab).pvalue, 0.69, 0.0051)
    # ---------------------------------------------------------------------------------------------------- avaliacao
    bad = 0
    for label, snippet, got, shown, tol in NEW:
        ok_ = snippet in TEX11 and abs(got - shown) <= tol + 1e-12
        if not ok_:
            bad += 1
            print(f"FALHA  {label}: {'trecho NAO esta no v11; ' if snippet not in TEX11 else ''}calculado {got:.6g}, no texto {shown:.6g} | {snippet[:90]}")
    print(f"(2) verificacoes novas: {len(NEW) - bad}/{len(NEW)} OK")
    return bad


def main():
    w1, shown = part1()
    b2 = part2()
    for _, snippet, *_ in NEW:
        shown.update(re.findall(r"\d+(?:\.\d+)?", snippet))
    toks11 = set(re.findall(r"\d+(?:\.\d+)?", re.sub(r"\\(?:ref|label|cite|includegraphics|bibliography\w*|usepackage|documentclass)\{[^}]*\}", " ", TEX11)))
    toks10 = set(re.findall(r"\d+(?:\.\d+)?", A.strip(A.V10)))
    pend = sorted(t for t in toks11 if t not in toks10 and t not in shown)
    print(f"(3) numeros do v11 fora do v10 e das listas verificadas (conferir a mao; {len(pend)}): {' '.join(pend)}")
    sys.exit(1 if (w1 or b2) else 0)


if __name__ == "__main__":
    main()
