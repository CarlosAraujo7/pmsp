"""Checagens das Entradas 327 e 327b (camada de memoria no DE) usadas por analysis/audit_cec_v16.py."""
import pandas as pd


def run(check, f, R):
    T = pd.read_csv(R / "entrada327_table.csv")
    F, Q = T[T.fun != "pooled"], T[T.fun == "pooled"].iloc[0]
    check("E327: state beyond the margin in none", len(F) == 8 and not ((F.state > 0.1) & (F.state > F.state_hw)).any(), "beyond the margin in none of the eight functions")
    check("E327: range of the memory layer", (f(F.memory.min()), f(F.memory.max())) == ("-0.03", "0.03"), "the history adds between $-0.03$ and $+0.03$ decades to the state")
    check("E327: pooled, function hidden", [f(v) for v in (Q.state, Q.state_hw, Q.memory, Q.memory_hw)] == ["0.96", "0.05", "0.01", "0.02"], r"the state gains $0.96\pm0.05$ decades", r"the history adds $0.01\pm0.02$")
    check("E327: registered control failed", int((F.planted - F.planted_hw > 0).sum()) == 2, "failed (detected in $2$ of $8$)")
    S = pd.read_csv(R / "entrada327b_sensitivity.csv").pivot(index="fun", columns="dose", values="detected")
    check("E327b: sensitivity at 0.3", ((S[0.3] == 3).sum(), (S[0.3] == 2).sum(), S.loc[7].max()) == (5, 2, 0), "in all three draws in five functions, in two of three in two more, and never in $f_7$")
    check("E327b: mostly missed at 0.1", S[0.1].sum() < 12, "at $\\pm0.1$ it is mostly missed")
