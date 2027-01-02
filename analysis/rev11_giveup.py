"""analysis/rev11_giveup.py (POST HOC, revisao interna do v17): probabilidade total, sob q = 1 e c = 0.4, de o KG e o Bayes-miope desistirem do RLS_2 enquanto ele ainda e' o melhor operador.
A desistencia e' definitiva (o RLS_1 nao muda a posteriori). Uma execucao para de ser seguida quando a posteriori de q = 0.3 cai abaixo de 1e-6 (erro desprezivel).
'inicial' = desistencia sem nenhum sucesso do RLS_2. Saida: results/rev11_giveup.csv"""
import numpy as np
import pandas as pd
from numba import njit

from pmsp import lo_ladder as LL


@njit(cache=True)
def run(n, T, P1, P2, Q, kg, N, seed):
    np.random.seed(seed)
    tot = ini = 0
    a, b, c = Q[0], Q[1], Q[2]
    for _ in range(N):
        i = 0
        while i < n and np.random.random() < 0.5:
            i += 1
        u = v = x = 1.0 / 3.0
        succ = 0
        for t in range(T):
            if i >= n or P2[i] <= P1[i] or u < 1e-6:
                break
            r, p1 = P2[i], P1[i]
            m = u * a + v * b + x * c
            p2 = m * r
            fu, fv, fx = u * (1 - a * r), v * (1 - b * r), x * (1 - c * r)
            go = p2 > p1
            if kg and not go:
                s = (u * a * a + v * b * b + x * c * c) / m
                gain = p2 * max(s * r, p1) + max((fu * a + fv * b + fx * c) * r, (1 - p2) * p1) - p1
                go = p2 + (T - t - 1) * gain > p1
            if not go:
                tot += 1
                ini += succ == 0
                break
            if np.random.random() < r:                    # q = 1
                u, v, x = u * a / m, v * b / m, x * c / m
                succ += 1
                i += 1
                while i < n and np.random.random() < 0.5:
                    i += 1
            else:
                z = fu + fv + fx
                u, v, x = fu / z, fv / z, fx / z
    return tot / N, ini / N


if __name__ == "__main__":
    Q, rows = np.array([0.3, 1.0, 3.0]), []
    for n in (100, 200, 400, 800, 1600):
        P1, P2 = LL.arrays(n, (1.0,))
        N = 40000 if n <= 400 else 10000
        for kg, name in ((1, "kg"), (0, "myopic")):
            a, b = run(n, int(0.4 * n * n), P1[0].copy(), P2[0].copy(), Q, kg, N, 11)
            rows.append(dict(n=n, arm=name, nrep=N, total=a, initial=b, hw=1.645 * (a * (1 - a) / N) ** 0.5))
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv("results/rev11_giveup.csv", index=False)
