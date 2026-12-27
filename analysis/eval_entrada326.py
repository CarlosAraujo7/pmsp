"""analysis/eval_entrada326.py (Entrada 326): eficiencia dos aprendizes com efeito plantado constante e por fase, por dose. Ganho sobre a escolha aleatoria, media de 24 funcoes, 90% (t). Pre-especificada."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

R = Path(__file__).resolve().parents[1] / "results"
D = pd.read_csv(R / "entrada326_phase.csv").drop_duplicates(["design", "delta", "fun", "inst", "seed_i"])
assert len(D) == 6 * 240
O = pd.read_csv(R / "entrada322_planted.csv").drop_duplicates(["delta", "fun", "inst", "seed_i"])
O = O.rename(columns={c: c.replace("|success", "") for c in O.columns if c.endswith("|success")}).assign(design="const")
A = pd.concat([D, O[[c for c in D.columns if c in O.columns]]], ignore_index=True)
HOST, TIMED = ["ql_std", "ql_rt", "ucb", "pg", "pm", "ap", "etc"], ["seg_eps", "seg_ucb", "etc_restart"]
hw = lambda d: stats.t.ppf(0.95, 23) * d.std(ddof=1) / 24 ** 0.5
rows, FM = [], {}
for (des, dl), G in A.groupby(["design", "delta"]):
    assert len(G) == 240
    F = G.groupby("fun")[["oracle", "rand"] + HOST + (TIMED if des == "phase" else [])].mean()
    FM[(des, dl)] = F
    phi = (F["rand"] - F["oracle"]).mean()
    for a in F.columns:
        d = F["rand"] - F[a]
        rows.append(dict(design=des, delta=dl, arm=a, gain=d.mean(), hw=hw(d), efficiency=d.mean() / phi, share_good=G[f"h_{a}"].mean()))
T = pd.DataFrame(rows)
T.to_csv(R / "entrada326_table.csv", index=False)
X = T.set_index(["design", "delta", "arm"])
e = X.efficiency
wins = {c: int(sum(X.gain[(*c, a)] > 0.1 and X.gain[(*c, a)] > X.hw[(*c, a)] for a in HOST)) for c in FM}
best = {c: max(e[(*c, a)] for a in HOST) for c in FM}
F9 = FM[("phase", 0.9)]
d3 = F9["etc"] - F9["etc_restart"]
dos = (0.25, 0.5, 0.75, 0.9)
ev = [
    ("P326-1", f"strong dose, ETC efficiency: constant {e[('const', .9, 'etc')]:.2f}, phase {e[('phase', .9, 'etc')]:.2f}", e[("phase", .9, "etc")] <= 0.5 * e[("const", .9, "etc")]),
    ("P326-2", "best of the seven, phase vs constant: " + ", ".join(f"{d}: {best[('phase', d)]:.2f} vs {best[('const', d)]:.2f}" for d in dos), all(best[("phase", d)] < best[("const", d)] for d in dos)),
    ("P326-3", f"strong dose, phase: restarted ETC - ETC = {d3.mean():.2f} +- {hw(d3):.2f} decades", d3.mean() - hw(d3) > 0),
    ("P326-4", f"weakest dose, phase: learners beyond the margin {wins[('phase', .25)]} of 7", wins[("phase", .25)] <= 1),
    ("P326-5", f"learners beyond the margin by dose: phase {[wins[('phase', d)] for d in dos]}, constant {[wins[('const', d)] for d in dos]}", all(wins[(k, a)] <= wins[(k, b)] for k in ("phase", "const") for a, b in zip(dos, dos[1:]))),
]
E = pd.DataFrame(ev, columns=["id", "observed", "held"])
E.to_csv(R / "entrada326_predictions_eval.csv", index=False)
pd.set_option("display.width", 220)
for v in ("gain", "hw", "efficiency", "share_good"):
    print(v); print(T.pivot(index="arm", columns=["design", "delta"], values=v).round(2).to_string())
print(E.to_string(index=False))
