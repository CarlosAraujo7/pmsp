"""
analysis/eval_entrada316.py (Entrada 316): analise PRE-ESPECIFICADA. Em decadas, ganho positivo = melhor, nas 20 execucoes de teste
de cada funcao, pareadas com as Entradas 313/314 (mesma semente):
  g_m      ganho do metodo m sobre a estrategia fixa validada V (Entrada 313), com meia-largura de 90% (t pareado);
  sch_m    ganho sobre o cronograma validado de tres segmentos (Entrada 313, coluna pick);
  VL_all   o metodo (entre os 20 desta entrada) de menor media nas execucoes de afinacao da funcao.
Comparacao com o credito de taxa de sucesso: a Entrada 314 (results/entrada314_per_function.csv, g_<host>).
Margem 0.1 decada; "beyond the margin" = media > 0.1 e extremo inferior de 90% > 0.
"""
from pathlib import Path
import hashlib

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
MARGIN = 0.1
if (R / "entrada316_prereg_hashes.txt").exists():
    for line in (R / "entrada316_prereg_hashes.txt").read_text().splitlines()[1:]:
        h, f = line.split("  ", 1)
        data = (ROOT / f).read_bytes()
        assert h in (hashlib.md5(data).hexdigest(), hashlib.md5(data.replace(b"\r\n", b"\n")).hexdigest(),
                     hashlib.md5(data.replace(b"\n", b"\r\n")).hexdigest()), f"hash changed: {f}"
HOST = ["ql_std", "ql_rt", "ucb", "pg", "pm", "ap", "etc"]
METHODS = [f"{m}|{c}" for c in ("log_incumbent", "rel_incumbent") for m in HOST] + \
          [f"{m}|{c}" for m in ("seg_eps", "seg_ucb") for c in ("success", "log_incumbent", "rel_incumbent")]
L = pd.read_csv(R / "entrada316_ctx20.csv").drop_duplicates(["stage", "fun", "inst", "seed_i"])
B = pd.read_csv(R / "entrada313_bracket3.csv").drop_duplicates(["stage", "fun", "inst", "seed_i"])
P = pd.read_csv(R / "entrada313_per_function.csv").set_index("fun")
E14 = pd.read_csv(R / "entrada314_per_function.csv").set_index("fun")
M = L.merge(B, on=["stage", "fun", "inst", "seed_i"], suffixes=("", "_b"))
assert len(M) == 720, len(M)


def gain(x):
    x = np.asarray(x, float)
    sd = x.std(ddof=1)
    hw = float(stats.t.ppf(0.95, len(x) - 1) * sd / np.sqrt(len(x))) if sd > 0 else 0.0
    return float(x.mean()), hw


rows = []
for fun, G in M.groupby("fun"):
    tu, te = G[G.stage == "tune"], G[G.stage == "test"]
    v, sch = P.loc[fun, "V"], P.loc[fun, "pick"]
    vl = tu[METHODS].mean().idxmin()
    r = dict(fun=fun, VL_all=vl, L3=float(P.loc[fun, "L3"]))
    for m in METHODS + ["VL_all"]:
        col = vl if m == "VL_all" else m
        r[f"g_{m}"], r[f"hw_{m}"] = gain(te[v] - te[col])
        r[f"sch_{m}"], r[f"schhw_{m}"] = gain(te[sch] - te[col])
    rows.append(r)
T = pd.DataFrame(rows)
T.to_csv(R / "entrada316_per_function.csv", index=False)
assert len(T) == 24

ALL = METHODS + ["VL_all"]
means = {m: float(T[f"g_{m}"].mean()) for m in ALL}
sch_f = T.L3 > MARGIN
nb_sch = {m: int(((T[f"sch_{m}"] > MARGIN) & (T[f"sch_{m}"] - T[f"schhw_{m}"] > 0) & sch_f).sum()) for m in ALL}
beyond_V = {m: int(((T[f"g_{m}"] > MARGIN) & (T[f"g_{m}"] - T[f"hw_{m}"] > 0)).sum()) for m in ALL}
succ_means = {h: float(E14[f"g_{h}"].mean()) for h in HOST}
improved = [h for h in HOST if means[f"{h}|log_incumbent"] > succ_means[h]]
best = max(METHODS, key=lambda m: means[m])
ev = [
    ("P316-1", f"max functions where a method beats the validated schedule beyond the margin, of {int(sch_f.sum())}: {max(nb_sch.values())} ({ {k: v for k, v in nb_sch.items() if v} })", max(nb_sch.values()) <= 2),
    ("P316-2", f"host learners improved by the f_opt-aligned credit over success credit: {len(improved)} of 7 ({improved})", len(improved) >= 5),
    ("P316-3", f"best method {best}: mean gain over V {means[best]:.3f} vs half the schedule's {0.5 * T.L3.mean():.3f}", means[best] < 0.5 * T.L3.mean()),
    ("P316-4", f"time-aware learners with practical aligned credit: seg_eps {means['seg_eps|rel_incumbent']:.3f}, seg_ucb {means['seg_ucb|rel_incumbent']:.3f} (> -0.48?)",
     means["seg_eps|rel_incumbent"] > -0.48 and means["seg_ucb|rel_incumbent"] > -0.48),
    ("P316-5", f"VL_all mean gain over V = {means['VL_all']:.3f}", means["VL_all"] < 0),
]
E = pd.DataFrame(ev, columns=["id", "observed", "held"])
E.to_csv(R / "entrada316_predictions_eval.csv", index=False)
S = pd.DataFrame({"mean_gain_over_V": means, "beyond_V": beyond_V, "beats_schedule": nb_sch}).round(3)
pd.set_option("display.width", 220)
print(S.sort_values("mean_gain_over_V", ascending=False).to_string())
print("\nsuccess-credit means (E314):", {k: round(v, 3) for k, v in succ_means.items()})
print()
print(E.to_string(index=False))
print(f"\nheld {int(E.held.sum())} of {len(E)}")
