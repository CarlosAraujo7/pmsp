"""Checagens da Entrada 322 (controle com efeito plantado) usadas por analysis/audit_cec_v15.py."""
from scipy.stats import spearmanr

HOST = ["ql_std", "ql_rt", "ucb", "pg", "pm", "ap", "etc"]
CR = ("success", "log_incumbent", "rel_incumbent")


def run(check, f, T, held, Q):
    X = {d: T[T.delta == d].set_index("arm") for d in (0.9, 0.5)}
    arms = [f"{m}|{c}" for m in HOST for c in CR]
    win = {d: [a for a in arms if X[d].gain[a] > 0.1 and X[d].gain[a] - X[d].hw[a] > 0] for d in X}
    check("E322: 4 of 4; six of seven with the success credit", held == (4, 4) and sum(a.endswith("|success") for a in win[0.9]) == 6, "(registered, $4$ of $4$). The five actions", "six of the seven learners gain beyond the margin", "six of seven gain")
    check("E322: oracle 1.54; best 0.87 and 0.84 (etc)", f(X[0.9].gain["oracle|success"]) == "1.54" and X[0.9].efficiency[arms].idxmax() == X[0.5].efficiency[arms].idxmax() == "etc|success"
          and (f(X[0.9].efficiency["etc|success"]), f(X[0.5].efficiency["etc|success"])) == ("0.87", "0.84"), "the oracle gains $1.54$ decades", "realises $0.87$ of the oracle's gain ($0.84$ at the weak dose)", "the best realises $87\\%$ of the effect")
    check("E322: 17 and 10 of 21", (len(win[0.9]), len(win[0.5])) == (17, 10), "$17$ of $21$ configurations gain at the strong dose and $10$ at the weak one")
    check("E322: policy gradient hardly learns", max(X[d].efficiency[f"pg|{c}"] for d in X for c in CR) < 0.05, "the policy gradient hardly learns in either")
    real = [Q.over_PS[m if c == "success" else f"{m}|{c}"] for m in HOST for c in CR]
    rho = spearmanr(X[0.9].efficiency[arms], real).correlation
    check("E322: Spearman -0.54, post hoc", f(rho) == "-0.54", "Spearman $-0.54$ over the $21$ configurations, which are not independent; post hoc", detail=str(rho))
