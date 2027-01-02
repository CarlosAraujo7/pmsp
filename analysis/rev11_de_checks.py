"""analysis/rev11_de_checks.py (POST HOC, revisao interna do v17): numeros novos do texto de DE e do laboratorio. Saida: results/rev11_checks.json"""
import itertools
import json

import numpy as np
import pandas as pd
from scipy import stats

from analysis.make_tables_cec_v16 import ladder

R, KEY = "results/", ["stage", "fun", "inst", "seed_i"]


def compute():
    A = pd.read_csv(R + "entrada314_learners.csv").drop_duplicates(KEY)
    B = pd.read_csv(R + "entrada316_ctx20.csv").drop_duplicates(KEY)
    L = ["ql_std", "ql_rt", "ucb", "pg", "pm", "ap", "etc"] + [c for c in B.columns if "|" in c]
    M = A.merge(B[KEY + [c for c in B.columns if "|" in c]], on=KEY)
    F = M[M.stage == "test"].groupby("fun")[L + ["rand"]].mean()
    D = (-F[L]).add(F["rand"], axis=0)
    w = D.apply(lambda d: stats.wilcoxon(d).pvalue)
    o = dict(n_cfg=len(L), median_neg=int((D.median() < 0).sum()), wilcoxon_lt_10=int((w < .1).sum()))
    P = pd.read_csv(R + "entrada320_per_function.csv")
    for k in ("SCH", "V", "PC", "PC_lo", "PS"):
        d = P["m_rand"] - P[f"m_{k}"]
        o["gain_" + k] = [round(float(d.mean()), 3), round(float(stats.t.ppf(.95, 23) * d.std(ddof=1) / 24 ** .5), 3)]
    e = pd.read_csv(R + "entrada322_table.csv")
    e = e[e.delta == .9].set_index("arm").efficiency
    X = pd.read_csv(R + "rev10_paired_random.csv", index_col=0).gain
    a = stats.rankdata([e[m + "|success"] for m in L[:7]])
    b = stats.rankdata([X[m] for m in L[:7]])
    r0 = np.corrcoef(a, b)[0, 1]
    r = np.array([np.corrcoef(a, p)[0, 1] for p in itertools.permutations(b)])
    o["spearman"], o["spearman_exact_p"] = round(float(r0), 3), round(float((np.abs(r) >= abs(r0) - 1e-12).mean()), 4)
    T = pd.read_csv(R + "entrada328_table.csv")
    T = T[T.fun != "pooled"]
    o["net_without_f7"] = round(float(T.net[T.net > T.net.min()].mean()), 3)
    E = ladder()
    B4 = pd.read_csv(R + "entrada324_table.csv").set_index(["arm", "cell"])["mean"]
    TH = pd.read_csv(R + "entrada329_threshold.csv").set_index(["arm", "cell"])["mean"]
    o["bkg_minus_B"] = {c: round(float(B4["bkg", c] - E.B[c]), 3) for c in E.index}
    o["memory_layer"] = {c: round(float(E.B[c] - E.Vti[c]), 3) for c in E.index}
    o["thompson_minus_Vti"] = {c: round(float(TH["thompson", c] - E.Vti[c]), 3) for c in E.index}
    o["myopic_minus_Vti"] = {c: round(float(B4["myopic", c] - E.Vti[c]), 3) for c in E.index}
    return o


if __name__ == "__main__":
    o = compute()
    json.dump(o, open(R + "rev11_checks.json", "w"), indent=1)
    print(json.dumps(o, indent=1))
