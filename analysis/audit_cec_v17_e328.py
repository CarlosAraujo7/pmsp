"""Checagens das Entradas 327 a 329 usadas por analysis/audit_cec_v17.py."""
import numpy as np
import pandas as pd

from analysis.eval_entrada328 import load
from experiment.run_c_active_entrada328 import FUNS


def run(check, f, R):
    T = pd.read_csv(R / "entrada327_table.csv")
    F, Q = T[T.fun != "pooled"], T[T.fun == "pooled"].iloc[0]
    check("E327: state beyond the margin in none", len(F) == 8 and not ((F.state > 0.1) & (F.state > F.state_hw)).any(), "beyond the margin in none of the eight functions")
    check("E327: range of the memory layer", (f(F.memory.min()), f(F.memory.max())) == ("-0.03", "0.03"), "the history adds between $-0.03$ and $+0.03$ decades to the state")
    check("E327: pooled, function hidden", [f(v) for v in (Q.state, Q.state_hw, Q.memory, Q.memory_hw)] == ["0.96", "0.05", "0.01", "0.02"], r"the state gains $0.96\pm0.05$ decades", r"the history adds $0.01\pm0.02$")
    check("E327: registered control failed", int((F.planted - F.planted_hw > 0).sum()) == 2, "failed (detected in $2$ of $8$)")
    T = pd.read_csv(R / "entrada328_table.csv")
    F, Q = T[T.fun != "pooled"].copy(), T[T.fun == "pooled"].iloc[0]
    check("E328: range of the memory layer", (f(F.memory.min()), f(F.memory.max())) == ("-0.02", "0.01"), "between $-0.02$ and $+0.01$ decades to the state")
    check("E328: upper limits below the margin", len(F) == 8 and (F.memory + F.memory_hw < 0.1).all(), "every upper limit is below the margin", "gain under $0.1$ decades over rules fitted on its state")
    check("E328: pooled", (f(Q.memory), f(Q.memory_hw)) == ("0.03", "0.01") and Q.memory > Q.memory_hw, r"it adds $0.03\pm0.01$, detectable but below the margin")
    check("E328: planted control", ((F.planted_detected == 3).sum(), (F.planted_detected == 2).sum()) == (7, 1), "in all three draws in seven functions and in two of three in the other")
    check("E328: cost of trying", ((F.net + F.net_hw < 0).sum(), (F.net - F.net_hw > 0).sum()) == (6, 2) and (f(F.net.mean()), f(F.net.min())) == ("-0.79", "-5.84"), "ends worse in six functions and better in two", "$-0.79$ decades, is mostly $f_7$ ($-5.84$)")
    b = F[F.net > 0]
    check("E328: where the cycle helps the constant gains as much", (abs(b.net - b.explore_const) < 0.01).all(), "where the best fixed continuation gains as much")
    c = [load(k)["cost"] for k in FUNS]
    h = np.array([x.mean(0).min() - x.min((1, 2)).mean() for x in c])
    check("E328: hindsight over the best fixed continuation", (f(h.min()), f(h.max()), int((h < 0.1).sum())) == ("0.07", "0.44", 2), "is worth only $0.07$ to $0.44$ decades, and less than the margin in two functions")
    H = pd.read_csv(R / "entrada329_threshold.csv").set_index(["arm", "cell"]).loss_levels
    v = [f"{H['tr', k]:.1f}" for k in ("X40", "XN200", "X400", "X800", "X1600")]
    check("E329: threshold rule", v == ["2.1", "2.3", "2.4", "2.9", "3.1"], "loses $2.1$, $2.3$, $2.4$, $2.9$ and $3.1$")
    v = [H["thompson", k] for k in ("X40", "XN200", "X400", "X800", "X1600")]
    check("E329: Thompson", (f"{min(v):.1f}", f"{max(v):.1f}") == ("2.2", "4.8"), "Thompson loses $2.2$ to $4.8$")
