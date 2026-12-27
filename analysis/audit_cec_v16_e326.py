"""Checagens da Entrada 326 (efeito plantado que muda com a fase) usadas por analysis/audit_cec_v16.py."""
import pandas as pd

HOST = ["ql_std", "ql_rt", "ucb", "pg", "pm", "ap", "etc"]


def run(check, f, R):
    T = pd.read_csv(R / "entrada326_table.csv")
    X = T.set_index(["design", "delta", "arm"])
    D = pd.read_csv(R / "entrada326_phase.csv")
    e = X.efficiency
    check("E326: ETC falls when the copy changes", (f(e["const", .9, "etc"]), f(e["phase", .9, "etc"])) == ("0.87", "0.12"), "falls from $0.87$ to $0.12$ of the oracle's gain at the strong dose")
    check("E326: adaptive pursuit loses little", (f(e["const", .9, "ap"]), f(e["phase", .9, "ap"])) == ("0.74", "0.66"), "adaptive pursuit goes from $0.74$ to $0.66$")
    G = D[(D.design == "phase") & (D.delta == .9)].groupby("fun")[["etc", "etc_restart"]].mean()
    d = G.etc - G.etc_restart
    check("E326: restart at the cuts", (f(d.mean()), f(1.7139 * d.std(ddof=1) / 24 ** .5)) == ("0.67", "0.32"), r"recovers $0.67\pm0.32$ decades")
    w = {k: [sum(X.gain[k, dl, a] > .1 and X.gain[k, dl, a] > X.hw[k, dl, a] for a in HOST) for dl in (.25, .5, .75, .9)] for k in ("phase", "const")}
    check("E326: detections by dose", w == {"phase": [1, 3, 6, 6], "const": [2, 4, 6, 6]}, "$1$, $3$, $6$ and $6$ of the seven learners", "against $2$, $4$, $6$ and $6$ when the copy is constant")
