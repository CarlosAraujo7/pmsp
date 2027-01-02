"""Checagens do DE no v17: ganhos pareados sobre a escolha aleatoria, controle plantado (322, 326) e tabelas geradas."""
import pandas as pd
from scipy import stats

from analysis.rev11_de_checks import compute

HOST = ["ql_std", "ql_rt", "ucb", "pg", "pm", "ap", "etc"]


def run(check, f, R, T, ROOT):
    X = pd.read_csv(R / "rev10_paired_random.csv", index_col=0)
    N = compute()
    b = X.gain.idxmax()
    n1, n19 = int((X.gain + X.hw < 0).sum()), int((X.gain + X.hw_sim < 0).sum())
    check("paired: none beats random; 24 and 19 worse", len(X) == 27 and X.gain.max() < 0 and (n1, n19) == (24, 19) and (f(-X.gain[b]), f(X.hw[b])) == ("0.06", "0.17"),
          "none of the $27$ configurations beats random choice", "The best is $0.06\\pm0.17$ decades behind; $24$ are worse with individual $90\\%$ intervals and $19$ with simultaneous ones (post hoc)", "none of $27$ learner configurations, with default settings, beats random choice and $19$ are worse (simultaneous intervals, post hoc)")
    P = {d: T[T.delta == d].set_index("arm") for d in (0.9, 0.5)}
    win = {d: sum(P[d].gain[f"{m}|success"] > 0.1 and P[d].gain[f"{m}|success"] > P[d].hw[f"{m}|success"] for m in HOST) for d in P}
    ef = {d: P[d].efficiency[[f"{m}|success" for m in HOST]] for d in P}
    check("E322", (win[0.9], win[0.5]) == (6, 4) and [f(v) for v in (P[0.9].gain["oracle|success"], P[0.5].gain["oracle|success"], ef[0.9].max(), ef[0.5].max(), ef[0.9].median(), ef[0.5].median())] == ["1.54", "0.78", "0.87", "0.84", "0.46", "0.16"],
          "six of the seven learners gain beyond the margin at the strong dose, where the oracle gains $1.54$ decades, and four at the weak dose, where it gains $0.78$", "realises $0.87$ and $0.84$ of the oracle's gain, but the median learner only $0.46$ and $0.16$", "six of seven learners find a strong planted effect")
    r = stats.spearmanr([P[0.9].efficiency[f"{m}|success"] for m in HOST], [X.gain[m] for m in HOST])
    check("planted efficiency against real gain", (f(r.statistic), f(N["spearman_exact_p"])) == ("-0.64", "0.14"), "rank correlation $-0.64$ over seven learners, exact $p=0.14$, so only suggestive")
    C = pd.read_csv(R / "entrada326_table.csv").set_index(["design", "delta", "arm"]).efficiency
    D = pd.read_csv(R / "entrada326_phase.csv")
    G = D[(D.design == "phase") & (D.delta == .9)].groupby("fun")[["etc", "etc_restart"]].mean()
    d = G.etc - G.etc_restart
    check("E326", [f(C["const", .9, "etc"]), f(C["phase", .9, "etc"]), f(C["const", .9, "ap"]), f(C["phase", .9, "ap"]), f(d.mean()), f(1.7139 * d.std(ddof=1) / 24 ** .5)] == ["0.87", "0.12", "0.74", "0.66", "0.67", "0.32"],
          "falls from $0.87$ to $0.12$", "it recovers $0.67\\pm0.32$ decades", "goes from $0.74$ to $0.66$")
    check("rev11: medians and Wilcoxon", (N["n_cfg"], N["median_neg"], N["wilcoxon_lt_10"]) == (27, 27, 26), "the median gain is negative for all $27$, and a Wilcoxon test gives $p<0.1$ for $26$")
    g = {k: N["gain_" + k] for k in ("SCH", "V", "PC", "PC_lo", "PS")}
    check("rev11: only the per-function schedule beats random", [k for k in g if g[k][0] > g[k][1]] == ["SCH"] and [f(v) for v in g["SCH"] + g["V"]] == ["0.95", "0.56", "0.32", "0.51"],
          "($+0.95\\pm0.56$)", "($+0.32\\pm0.51$)", "nor is any policy that does not know the function detectably better")
    check("rev11: net cost without f7", f(N["net_without_f7"]) == "-0.07", "without it, it is $-0.07$")
    U = pd.read_csv(R / "rev11_giveup.csv").set_index(["arm", "n"]).total
    check("rev11: total give-up probability", [f"{100 * U[a, n]:.0f}" for a in ("kg", "myopic") for n in (100, 1600)] == ["15", "12", "40", "36"], "in $15\\%$ of the runs with $q=1$ at $n=100$ and in $12\\%$ at $n=1600$, and Bayes-myopic in $40\\%$ and $36\\%$")
    from analysis.make_tables_cec_v17 import de20, drift, ladder_table
    check("generated tables are current", all((ROOT / "cec" / a).read_text(encoding="utf-8") == "\n".join(b) + "\n" for a, b in (("tab_ladder_v17.tex", ladder_table()), ("tab_drift_v17.tex", drift()), ("tab_de20_v17.tex", de20()))))
