"""
analysis/eval_entrada313.py (Entrada 313): analise PRE-ESPECIFICADA (congelada com o pre-registro).
Por funcao, em decadas (log10 do erro, ganho positivo = melhor):
  V      estrategia fixa validada: a de menor media de lg[A,A,A] nas execucoes de afinacao;
  U3     limite de retrospecto: media no teste de lg_V - min_{ABC} lg (125 politicas);
  U2     o mesmo so' com as 45 politicas de dois segmentos (A,B,B) e (A,A,B);
  null3  o mesmo limite com o ruido apenas: Y0[p] = max(Y[p] - media_teste[p] + media_teste[V], -8); net3 = U3 - null3;
  L3     politica de tres segmentos escolhida pela media na afinacao, avaliada no teste: media de lg_V - lg_escolhida, com meia-largura
         de 90% (t de Student sobre as execucoes de teste, pareadas);
  Dhat   diagnostico pre-execucao so' com a afinacao: deixa uma instancia de fora, escolhe V e a politica nas outras 4, mede o ganho
         na deixada; media das 5.
Margem 0.1 decada.
"""
from pathlib import Path
import hashlib
import sys

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
MARGIN = 0.1
if (R / "entrada313_prereg_hashes.txt").exists():
    for line in (R / "entrada313_prereg_hashes.txt").read_text().splitlines()[1:]:
        h, f = line.split("  ", 1)
        data = (ROOT / f).read_bytes()
        assert h in (hashlib.md5(data).hexdigest(), hashlib.md5(data.replace(b"\r\n", b"\n")).hexdigest(),
                     hashlib.md5(data.replace(b"\n", b"\r\n")).hexdigest()), f"hash changed: {f}"

NS = 5
P3 = [(a, b, c) for a in range(NS) for b in range(NS) for c in range(NS)]
P2 = sorted({(a, b, b) for a in range(NS) for b in range(NS)} | {(a, a, b) for a in range(NS) for b in range(NS)})
COLS3 = [f"lg{a}{b}{c}" for a, b, c in P3]
COLS2 = [f"lg{a}{b}{c}" for a, b, c in P2]
FIX = [f"lg{a}{a}{a}" for a in range(NS)]

D = pd.read_csv(R / "entrada313_bracket3.csv")
D = D.drop_duplicates(["stage", "fun", "inst", "seed_i"])
rows = []
for fun, G in D.groupby("fun"):
    tu, te = G[G.stage == "tune"], G[G.stage == "test"]
    v = tu[FIX].mean().idxmin()
    yV = te[v].to_numpy()
    Y3 = te[COLS3].to_numpy()
    U3 = float((yV - Y3.min(axis=1)).mean())
    U2 = float((yV - te[COLS2].to_numpy().min(axis=1)).mean())
    Y0 = np.maximum(Y3 - Y3.mean(axis=0) + yV.mean(), -8.0)
    null3 = float((yV - Y0.min(axis=1)).mean())
    pick = tu[COLS3].mean().idxmin()
    d = yV - te[pick].to_numpy()
    L3 = float(d.mean())
    L3hw = float(stats.t.ppf(0.95, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))) if d.std(ddof=1) > 0 else 0.0
    dh = []
    for out in sorted(tu.inst.unique()):
        a, b = tu[tu.inst != out], tu[tu.inst == out]
        va = a[FIX].mean().idxmin()
        pa = a[COLS3].mean().idxmin()
        dh.append(float((b[va] - b[pa]).mean()))
    floor = bool((te[FIX].to_numpy() <= -7.999).all())
    rows.append(dict(fun=fun, V=v, U3=U3, U2=U2, null3=null3, net3=U3 - null3, L3=L3, L3_hw=L3hw, L3_lo=L3 - L3hw,
                     pick=pick, Dhat=float(np.mean(dh)), floor=floor, n_test=len(te), n_tune=len(tu)))
T = pd.DataFrame(rows)
T.to_csv(R / "entrada313_per_function.csv", index=False)
assert len(T) == 24 and (T.n_test == 20).all() and (T.n_tune == 10).all(), T[["fun", "n_test", "n_tune"]]

rho = float(stats.spearmanr(T.Dhat, T.L3).correlation)
ev = [
    ("P313-1", f"net3 > margin in {int((T.net3 > MARGIN).sum())} of 24", int((T.net3 > MARGIN).sum()) >= 6),
    ("P313-2", f"L3 lower 90% end > 0 in {int((T.L3_lo > 0).sum())} of 24 (and L3 > margin)", int(((T.L3_lo > 0) & (T.L3 > MARGIN)).sum()) >= 3),
    ("P313-3", f"mean U3 - U2 = {float((T.U3 - T.U2).mean()):.3f}", float((T.U3 - T.U2).mean()) >= 0.1),
    ("P313-4", f"Spearman(Dhat, L3) = {rho:.3f}", rho >= 0.5),
    ("P313-5", f"mean L3 = {float(T.L3.mean()):.3f}", float(T.L3.mean()) < 0.3),
    ("P313-6", f"functions at the floor = {int(T.floor.sum())}", int(T.floor.sum()) <= 2),
]
E = pd.DataFrame(ev, columns=["id", "observed", "held"])
E.to_csv(R / "entrada313_predictions_eval.csv", index=False)
pd.set_option("display.width", 220)
print(T.round(3).to_string(index=False))
print()
print(E.to_string(index=False))
print(f"\nheld {int(E.held.sum())} of {len(E)}")
