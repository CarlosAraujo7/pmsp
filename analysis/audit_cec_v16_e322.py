"""Checagens da Entrada 322 (controle com efeito plantado) usadas por analysis/audit_cec_v16.py."""
from scipy.stats import spearmanr

HOST = ["ql_std", "ql_rt", "ucb", "pg", "pm", "ap", "etc"]
CR = ("success", "log_incumbent", "rel_incumbent")


def run(check, f, T, held, Q):
    X = {d: T[T.delta == d].set_index("arm") for d in (0.9, 0.5)}
    arms = [f"{m}|{c}" for m in HOST for c in CR]
    win = {d: [a for a in arms if X[d].gain[a] > 0.1 and X[d].gain[a] - X[d].hw[a] > 0] for d in X}
    n_win = {d: sum(a.endswith("|success") for a in win[d]) for d in X}
    check("E322: six and four of seven with the success credit", (n_win[0.9], n_win[0.5]) == (6, 4), "six of the seven learners gain beyond the margin at the strong dose", "and four at the weak dose", "six of seven learners find it at a strong dose and four at a weak one")
    eff = {d: X[d].efficiency[[f"{m}|success" for m in HOST]] for d in X}
    check("E322: oracle, best and median", (f(X[0.9].gain["oracle|success"]), f(X[0.5].gain["oracle|success"])) == ("1.54", "0.78") and all(eff[d].idxmax() == "etc|success" for d in X)
          and [f(eff[0.9].max()), f(eff[0.5].max()), f(eff[0.9].median()), f(eff[0.5].median())] == ["0.87", "0.84", "0.46", "0.16"],
          "the oracle gains $1.54$ decades", "where it gains $0.78$", "realises $0.87$ and $0.84$ of the oracle's gain, but the median learner only $0.46$ and $0.16$")
    check("E322: 17 and 10 of 21", (len(win[0.9]), len(win[0.5])) == (17, 10), "$17$ of $21$ configurations gain at the strong dose and $10$ at the weak one")
    check("E322: policy gradient hardly learns", max(X[d].efficiency[f"pg|{c}"] for d in X for c in CR) < 0.05, "the policy gradient hardly learns in either")
