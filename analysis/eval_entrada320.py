"""
analysis/eval_entrada320.py (Entrada 320, camada D1 da oitava revisao): reanalise REGISTRADA. Comparadores que NAO conhecem a funcao, no DE em D = 20.
A estrategia e o cronograma validados das Entradas 313-317 sao escolhidos POR FUNCAO, informacao que os aprendizes nao tem. Aqui os competidores agregados sao
escolhidos nas execucoes de AFINACAO de todas as funcoes juntas (media simples do log do erro, cada funcao com o mesmo peso):
  PS = estrategia agregada (melhor de 5);  PC = cronograma agregado (melhor de 125);
  PS_lo / PC_lo = o mesmo, deixando a funcao avaliada fora da escolha (nem a familia e' conhecida).
Ganhos no TESTE (20 execucoes por funcao), pareados pela execucao; media sobre as 24 funcoes com intervalo de 90% (t sobre funcoes).
Uso: python analysis/eval_entrada320.py [--smoke]  (--smoke: numeros aleatorios no lugar dos erros; nao grava)
"""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
SMOKE = "--smoke" in sys.argv
if not SMOKE:
    for line in (R / "entrada320_prereg_hashes.txt").read_text().splitlines()[1:]:
        h, f = line.split("  ", 1)
        d = (ROOT / f).read_bytes()
        assert h in {hashlib.md5(x).hexdigest() for x in (d, d.replace(b"\r\n", b"\n"), d.replace(b"\n", b"\r\n"))}, f"hash changed: {f}"
KEY = ["stage", "fun", "inst", "seed_i"]
B = pd.read_csv(R / "entrada313_bracket3.csv").drop_duplicates(KEY)
A14 = pd.read_csv(R / "entrada314_learners.csv").drop_duplicates(KEY)
A16 = pd.read_csv(R / "entrada316_ctx20.csv").drop_duplicates(KEY)
P = pd.read_csv(R / "entrada313_per_function.csv").set_index("fun")
L14 = ["ql_std", "ql_rt", "ucb", "pg", "pm", "ap", "etc"]
L16 = [c for c in A16.columns if "|" in c]
LEARN = L14 + L16
assert len(LEARN) == 27
M = B.merge(A14[KEY + ["rand"] + L14], on=KEY).merge(A16[KEY + L16], on=KEY)
assert len(M) == 720
SCH = [f"lg{a}{b}{c}" for a in range(5) for b in range(5) for c in range(5)]
STR = [f"lg{a}{a}{a}" for a in range(5)]
if SMOKE:
    rng = np.random.default_rng(0)
    M[SCH + LEARN + ["rand"]] = rng.normal(size=(len(M), len(SCH) + len(LEARN) + 1))
tune = M[M.stage == "tune"].groupby("fun")[SCH].mean()
ps, pc = tune[STR].mean().idxmin(), tune[SCH].mean().idxmin()
rows = []
for fun, te in M[M.stage == "test"].groupby("fun"):
    rest = tune.drop(index=fun)
    psl, pcl = rest[STR].mean().idxmin(), rest[SCH].mean().idxmin()
    ref = {"V": P.loc[fun, "V"], "SCH": P.loc[fun, "pick"], "PS": ps, "PC": pc, "PS_lo": psl, "PC_lo": pcl}
    r = dict(fun=int(fun), PS_lo_pick=psl, PC_lo_pick=pcl)
    for k, c in ref.items():
        r[f"m_{k}"] = te[c].mean()
    for m in LEARN + ["rand"]:
        r[f"m_{m}"] = te[m].mean()
        for k in ("PS", "PC"):
            d = (te[ref[k]] - te[m]).to_numpy()
            r[f"{m}>{k}"], r[f"hw_{m}>{k}"] = d.mean(), stats.t.ppf(0.95, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    rows.append(r)
T = pd.DataFrame(rows)


def over(a, b):
    """ganho medio de a sobre b (decadas) e meia-largura de 90% sobre as funcoes."""
    d = (T[f"m_{b}"] - T[f"m_{a}"]).to_numpy()
    return float(d.mean()), float(stats.t.ppf(0.95, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)))


S = []
for m in LEARN + ["rand", "V", "SCH", "PC", "PS", "PS_lo", "PC_lo"]:
    g1, h1 = over(m, "PS")
    g2, h2 = over(m, "PC")
    row = dict(method=m, over_PS=g1, hw_PS=h1, over_PC=g2, hw_PC=h2)
    if m in LEARN + ["rand"]:
        for k in ("PS", "PC"):
            x, hx = T[f"{m}>{k}"], T[f"hw_{m}>{k}"]
            row[f"better_{k}"] = int(((x > 0.1) & (x - hx > 0)).sum())
            row[f"worse_{k}"] = int(((x < -0.1) & (x + hx < 0)).sum())
    S.append(row)
S = pd.DataFrame(S).set_index("method")
Lr = S.loc[LEARN]
nps, npc = int((Lr.over_PS > 0.1).sum()), int((Lr.over_PC > 0.1).sum())
ev = [
    ("P320-1", f"pooled schedule {pc} over pooled strategy {ps}: {S.loc['PC', 'over_PS']:.3f} +- {S.loc['PC', 'hw_PS']:.3f}", bool(S.loc["PC", "over_PS"] > 0.1)),
    ("P320-2", f"learners with mean gain > 0.1 over the pooled strategy: {nps} of 27 (best {Lr.over_PS.idxmax()} {Lr.over_PS.max():.3f})", nps <= 3),
    ("P320-3", f"learners with mean gain > 0.1 over the pooled schedule: {npc} of 27 (best {Lr.over_PC.idxmax()} {Lr.over_PC.max():.3f})", npc == 0),
    ("P320-4", f"label within strategies, V over the pooled strategy: {S.loc['V', 'over_PS']:.3f} +- {S.loc['V', 'hw_PS']:.3f}", bool(S.loc["V", "over_PS"] >= 0.2)),
]
E = pd.DataFrame(ev, columns=["id", "observed", "held"])
pd.set_option("display.width", 200)
print(S.sort_values("over_PS", ascending=False).round(3).to_string())
print(E.to_string(index=False))
if not SMOKE:
    T.to_csv(R / "entrada320_per_function.csv", index=False)
    S.to_csv(R / "entrada320_table.csv")
    E.to_csv(R / "entrada320_predictions_eval.csv", index=False)
