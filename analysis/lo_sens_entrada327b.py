"""analysis/lo_sens_entrada327b.py (Entrada 327b, POST HOC, depois da falha do controle P327-4): sensibilidade do estimador da camada de memoria no DE.
Defeito do controle registrado: +-0.3 somado as duas melhores acoes so' cria valor se a distancia entre elas for menor que 0.6 decada; em tres funcoes o teto (bit exato) foi zero.
Aqui, para cada B, a segunda melhor acao e' antes igualada em media a' melhor (o ruido por execucao fica), e so' entao recebe o bit, com dose d = 0.1, 0.2, 0.3, 0.5.
Leitura do bit na historia: h + N(0, 0.5), que erra o bit em 16% das execucoes; a leitura otima vale 0.68 do teto. Media de 3 sorteios do bit.
Tambem: regras da historia SEM a escolha por validacao interna, contra a melhor continuacao fixa."""
import numpy as np
import pandas as pd

from analysis.eval_entrada327 import FUNS, R, ci, load
from pmsp import de_memory as M


def sens(X, d, seed):
    r = np.random.default_rng(1000 + seed)
    n = len(X["cost"])
    h = r.integers(0, 2, n)
    noisy = h + 0.5 * r.normal(size=n)
    cost = X["cost"].copy()
    m = cost.mean(0)
    B1 = int(np.unravel_index(m.argmin(), m.shape)[0])
    C1, C2 = np.argsort(m[B1])[:2]
    cost[:, :, C2] += (m[:, C1] - m[:, C2])[None]
    s = np.where(h == 1, d, -d)[:, None]
    cost[:, :, C1] += s
    cost[:, :, C2] -= s
    add = lambda z: (np.c_[X["h1"], z], np.concatenate([X["h2"], np.repeat(z[:, None, None], M.K, 1)], 2))
    st = [("const", X["s1"], X["s2"]), ("ridge", X["s1"], X["s2"])]
    vs = M.value_cv(st, cost, 240, 327 + seed)
    return [vs - M.value_cv(st + [("ridge", *add(z))], cost, 240, 327 + seed) for z in (noisy, h.astype(float))]


if __name__ == "__main__":
    rows, un = [], []
    for fun in FUNS:
        X = load(fun)
        for d in (0.1, 0.2, 0.3, 0.5):
            Z = [sens(X, d, s) for s in range(3)]
            g = [ci(z[0]) for z in Z]
            rows.append(dict(fun=fun, dose=d, gain=np.mean([a for a, _ in g]), detected=sum(a - b > 0 for a, b in g), ceiling=np.mean([z[1].mean() for z in Z])))
        c = M.value_cv([("const", X["s1"], X["s2"])], X["cost"], 240, 327)
        for cl, a, b in (("state", "s1", "s2"), ("history", "h1", "h2")):
            for k in ("ridge", "trees"):
                g, w = ci(c - M.value_cv([(k, X[a], X[b])], X["cost"], 240, 327, inner=2))
                un.append(dict(fun=fun, cls=cl, model=k, gain=g, hw=w))
        print(fun, flush=True)
    S, U = pd.DataFrame(rows), pd.DataFrame(un)
    S.to_csv(R / "entrada327b_sensitivity.csv", index=False)
    U.to_csv(R / "entrada327b_ungated.csv", index=False)
    print(S.pivot(index="fun", columns="dose", values=["gain", "detected", "ceiling"]).round(2).to_string())
    print(U.pivot(index="fun", columns=["cls", "model"], values=["gain", "hw"]).round(2).to_string())
