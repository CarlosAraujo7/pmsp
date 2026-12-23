"""
analysis/eval_entrada314.py (Entrada 314): analise PRE-ESPECIFICADA. Tudo em decadas, ganho positivo = melhor, nas 20 execucoes de
teste de cada funcao, pareadas com a Entrada 313 (mesma semente):
  V      estrategia fixa validada (Entrada 313);  SCH  cronograma de tres segmentos validado (Entrada 313, coluna pick);
  g_m    ganho do metodo m sobre V: media de lg_V - lg_m, com meia-largura de 90% (t, pareado);
  VL     aprendiz validado por funcao: o metodo (exceto rand) de menor media nas execucoes de afinacao;
  vs_SCH ganho de cada metodo sobre o cronograma validado: media de lg_SCH - lg_m.
Margem 0.1 decada. "Beyond the margin" = media > 0.1 e extremo inferior de 90% > 0.
"""
from pathlib import Path
import hashlib

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
MARGIN = 0.1
if (R / "entrada314_prereg_hashes.txt").exists():
    for line in (R / "entrada314_prereg_hashes.txt").read_text().splitlines()[1:]:
        h, f = line.split("  ", 1)
        data = (ROOT / f).read_bytes()
        assert h in (hashlib.md5(data).hexdigest(), hashlib.md5(data.replace(b"\r\n", b"\n")).hexdigest(),
                     hashlib.md5(data.replace(b"\n", b"\r\n")).hexdigest()), f"hash changed: {f}"

LEARN = ["ql_std", "ql_rt", "ucb", "pg", "pm", "ap", "etc"]
METHODS = ["rand"] + LEARN
L = pd.read_csv(R / "entrada314_learners.csv").drop_duplicates(["stage", "fun", "inst", "seed_i"])
B = pd.read_csv(R / "entrada313_bracket3.csv").drop_duplicates(["stage", "fun", "inst", "seed_i"])
P = pd.read_csv(R / "entrada313_per_function.csv").set_index("fun")
M = L.merge(B, on=["stage", "fun", "inst", "seed_i"], suffixes=("", "_b"))
assert len(M) == 720, len(M)


def gain(x):
    x = np.asarray(x, float)
    hw = float(stats.t.ppf(0.95, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))) if x.std(ddof=1) > 0 else 0.0
    return float(x.mean()), hw


rows = []
for fun, G in M.groupby("fun"):
    tu, te = G[G.stage == "tune"], G[G.stage == "test"]
    v, sch = P.loc[fun, "V"], P.loc[fun, "pick"]
    vl = tu[LEARN].mean().idxmin()
    r = dict(fun=fun, V=v, SCH=sch, VL=vl, L3=float(P.loc[fun, "L3"]), n_test=len(te))
    for m in METHODS + ["VL"]:
        col = vl if m == "VL" else m
        g, hw = gain(te[v] - te[col])
        s, shw = gain(te[sch] - te[col])
        r[f"g_{m}"], r[f"hw_{m}"], r[f"sch_{m}"], r[f"schhw_{m}"] = g, hw, s, shw
    rows.append(r)
T = pd.DataFrame(rows)
T.to_csv(R / "entrada314_per_function.csv", index=False)
assert len(T) == 24 and (T.n_test == 20).all()

beyond = lambda m: (T[f"g_{m}"] > MARGIN) & (T[f"g_{m}"] - T[f"hw_{m}"] > 0)
beats_sch = lambda m: (T[f"sch_{m}"] > MARGIN) & (T[f"sch_{m}"] - T[f"schhw_{m}"] > 0)
sch_funs = T.L3 > MARGIN
means = {m: float(T[f"g_{m}"].mean()) for m in METHODS + ["VL"]}
best = max(LEARN, key=lambda m: means[m])
rho = float(stats.spearmanr(T.L3, T[f"g_{best}"]).correlation)
n_beat_sch = {m: int((beats_sch(m) & sch_funs).sum()) for m in LEARN + ["VL"]}
ev = [
    ("P314-1", f"max over learners (and VL) of functions where it beats the validated schedule beyond the margin, among the {int(sch_funs.sum())} with schedule gain: {max(n_beat_sch.values())} ({n_beat_sch})",
     max(n_beat_sch.values()) <= 2),
    ("P314-2", f"best learner {best}: mean gain over V {means[best]:.3f} vs half the schedule's {0.5 * T.L3.mean():.3f}", means[best] < 0.5 * T.L3.mean()),
    ("P314-3", f"learners with mean gain over V < 0: {sum(means[m] < 0 for m in LEARN)} of 7 ({ {m: round(means[m], 3) for m in LEARN} })",
     sum(means[m] < 0 for m in LEARN) >= 5),
    ("P314-4", f"Spearman(L3, gain of best learner {best}) = {rho:.3f}", rho >= 0.4),
    ("P314-5", f"random: mean gain over V = {means['rand']:.3f}", means["rand"] < 0),
    ("P314-6", f"validated learner VL: mean gain over V {means['VL']:.3f}, beyond the margin in {int(beyond('VL').sum())} functions; schedule beyond in {int(((P.L3_lo > 0) & (P.L3 > MARGIN)).sum())}",
     int(beyond("VL").sum()) < int(((P.L3_lo > 0) & (P.L3 > MARGIN)).sum())),
]
E = pd.DataFrame(ev, columns=["id", "observed", "held"])
E.to_csv(R / "entrada314_predictions_eval.csv", index=False)
pd.set_option("display.width", 250)
cols = ["fun", "V", "SCH", "VL", "L3"] + [f"g_{m}" for m in METHODS + ["VL"]]
print(T[cols].round(2).to_string(index=False))
print("\nmeans over functions:", {k: round(v, 3) for k, v in means.items()})
print("beyond margin over V:", {m: int(beyond(m).sum()) for m in METHODS + ["VL"]})
print()
print(E.to_string(index=False))
print(f"\nheld {int(E.held.sum())} of {len(E)}")
