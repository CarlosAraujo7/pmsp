"""
analysis/lo_patience_entrada325.py (Entrada 325, passo C, descritiva): paciencia de cada regra. A partir da prior uniforme e do nivel 0, com H = 0.4 n^2, conta quantas falhas
SEGUIDAS do RLS_2 a regra tolera antes de passar ao RLS_1 (que nao informa sobre q; nos niveis seguintes a vantagem do RLS_2 so' cai). Calculo deterministico, sem simulacao.
Pr(abandono | q) >= (1 - 2q/n)^F, com F o numero de falhas toleradas. Saida: results/entrada325_patience.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

from pmsp import lo_block as BK
from pmsp import lo_ladder as LL

Q = np.array([0.3, 1.0, 3.0])


def patience(rule, n, c=0.4):
    P1, P2 = LL.arrays(n, (1.0,))
    P1, P2 = P1[0].copy(), P2[0].copy()
    T, p, p1 = int(c * n * n), Q * P2[0], P1[0]
    lw = np.log(np.full(3, 1 / 3))
    for F in range(T):
        post = np.exp(lw - lw.max()); post /= post.sum()
        mu = float(post @ p)
        if mu <= p1:
            if rule == "myopic":
                return F
            if rule == "kg":
                ms, mf = (post @ p ** 2) / mu, (post @ (p * (1 - p))) / (1 - mu)
                nu = max(mu * max(p1, ms) + (1 - mu) * max(p1, mf) - max(p1, mu), 0.0)
                if mu + (T - F - 1) * nu <= p1:
                    return F
            elif not BK.explore(0, 0, n, T - F, P1, P2, Q, post, p, mu, 1, np.zeros(1), np.zeros(1, np.int64), np.zeros(3)):
                return F
        lw += np.log1p(-p)
    return T


if __name__ == "__main__":
    rows = []
    for n in (100, 200, 400, 800, 1600, 3200, 6400):
        for rule in ("myopic", "kg", "bkg"):
            F = patience(rule, n)
            rows.append(dict(n=n, rule=rule, failures=F, per_n=F / n, per_nlogn=F / (n * np.log(n)), p_abandon_q1=(1 - 2 / n) ** F, p_abandon_q3=(1 - 6 / n) ** F))
    D = pd.DataFrame(rows)
    D.to_csv(Path(__file__).resolve().parents[1] / "results" / "entrada325_patience.csv", index=False)
    print(D.round(4).to_string(index=False))
