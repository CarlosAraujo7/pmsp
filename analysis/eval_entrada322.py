"""analysis/eval_entrada322.py (Entrada 322): os aprendizes do DE detectam uma acao boa plantada? Media sobre 24 funcoes, intervalo de 90% (t sobre funcoes)."""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
for line in (R / "entrada322_prereg_hashes.txt").read_text().splitlines()[1:]:
    h, f = line.split("  ", 1)
    d = (ROOT / f).read_bytes()
    assert h in {hashlib.md5(x).hexdigest() for x in (d, d.replace(b"\r\n", b"\n"), d.replace(b"\n", b"\r\n"))}, f"hash changed: {f}"
D = pd.read_csv(R / "entrada322_planted.csv").drop_duplicates(["delta", "fun", "inst", "seed_i"])
assert len(D) == 480
arms = [c for c in D.columns if "|" in c and not c.startswith("h_")]
L = [a for a in arms if a.split("|")[0] not in ("oracle", "fixed", "rand")]
rows = []
for delta, G in D.groupby("delta"):
    F = G.groupby("fun")[arms].mean()
    comp = min(("fixed|success", "rand|success"), key=lambda a: F[a].mean())   # o melhor competidor sem informacao, escolhido a favor dele
    phi = (F[comp] - F["oracle|success"]).mean()
    for a in L + ["oracle|success", "rand|success", "fixed|success"]:
        d = F[comp] - F[a]
        rows.append(dict(delta=delta, arm=a, comp=comp, gain=d.mean(), hw=stats.t.ppf(0.95, 23) * d.std(ddof=1) / 24 ** 0.5, efficiency=d.mean() / phi, share_k=G[f"h_{a}"].mean()))
T = pd.DataFrame(rows)
T.to_csv(R / "entrada322_table.csv", index=False)
hi, lo = T[(T.delta == 0.9) & T.arm.isin(L)].set_index("arm"), T[(T.delta == 0.5) & T.arm.isin(L)].set_index("arm")
ok = lambda X: X[(X.gain > 0.1) & (X.gain - X.hw > 0)]
s9 = [a for a in ok(hi).index if a.endswith("|success")]
ev = [
    ("P322-1", f"strong dose: success-credit learners that gain beyond the margin: {len(s9)} of 7", len(s9) >= 4),
    ("P322-2", f"strong dose: best efficiency {hi.efficiency.max():.2f} ({hi.efficiency.idxmax()})", bool(hi.efficiency.max() >= 0.5)),
    ("P322-3", f"best efficiency falls with the dose: {hi.efficiency.max():.2f} -> {lo.efficiency.max():.2f}", bool(lo.efficiency.max() < hi.efficiency.max())),
    ("P322-4", f"learner configurations that gain beyond the margin: strong {len(ok(hi))}, weak {len(ok(lo))} of 21", len(ok(lo)) < len(ok(hi))),
]
E = pd.DataFrame(ev, columns=["id", "observed", "held"])
E.to_csv(R / "entrada322_predictions_eval.csv", index=False)
pd.set_option("display.width", 200)
print(T.round(3).to_string(index=False)); print(E.to_string(index=False))
