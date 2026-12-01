"""PILOTO (exploratorio, nao registrado): reconhecer a classe da funcao BBOB a partir de uma amostra aleatoria de 100 pontos (o custo da populacao inicial) e aplicar a estrategia de DE validada para a classe reconhecida.
Avaliacoes: (1) CLASSE VISTA: treino nas instancias 1-5 de cada funcao, teste nas instancias 6-15 (instancias novas de funcoes conhecidas, rotulo oculto); (2) CLASSE NAO VISTA (leave-one-function-out):
a estrategia vem dos k vizinhos mais proximos no espaco de atributos entre as OUTRAS 23 funcoes. Ganhos em decadas sobre o aleatorio (de_test_base_entrada289.csv), unidade = a funcao."""
import sys

import psutil

psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
sys.path.insert(0, r"C:\Pesquisas\PMSP_Learnheuristic")
import numpy as np
import pandas as pd
from scipy import stats

from pmsp import de_host as DH

FUN = list(range(1, 25))
S = 6            # amostras independentes por instancia
NP, D = 100, 10


def features(f, rng):
    X = rng.uniform(-5, 5, (NP, D))
    y = np.asarray(f(X), float)
    yy = y - y.min()
    z = np.log10(yy + 1e-3 * np.median(yy) + 1e-12)
    A = np.c_[np.ones(NP), X]
    c, *_ = np.linalg.lstsq(A, y, rcond=None)
    sst = ((y - y.mean()) ** 2).sum()
    r2lin = 1 - ((y - A @ c) ** 2).sum() / sst
    A2 = np.c_[np.ones(NP), X, X ** 2]
    c2, *_ = np.linalg.lstsq(A2, y, rcond=None)
    r2quad = 1 - ((y - A2 @ c2) ** 2).sum() / sst
    ib = int(np.argmin(y))
    dist = np.linalg.norm(X - X[ib], axis=1)
    fdc = stats.spearmanr(y, dist).statistic
    rowcorr = np.mean([abs(stats.spearmanr(y, X[:, j]).statistic) for j in range(D)])
    return np.array([stats.skew(y), stats.kurtosis(y), stats.skew(z), stats.kurtosis(z), np.std(yy) / (np.mean(yy) + 1e-300), np.median(yy) / (np.mean(yy) + 1e-300), r2lin, r2quad, fdc, rowcorr,
                     np.log10(np.max(yy) / (np.median(yy) + 1e-300) + 1.0)])


rows = []
for fun in FUN:
    for inst in range(1, 16):
        f, fopt = DH.bbob(fun, inst)
        rng = np.random.default_rng(55_000_000 + fun * 10_000 + inst * 100)
        for s in range(S):
            rows.append([fun, inst] + list(features(f, rng)))
Fm = pd.DataFrame(rows, columns=["fun", "inst"] + [f"x{k}" for k in range(11)])
cols = [c for c in Fm.columns if c.startswith("x")]
tr, te = Fm[Fm.inst <= 5], Fm[Fm.inst >= 6]
mu, sd = tr[cols].mean(), tr[cols].std() + 1e-12
Ztr, Zte = ((tr[cols] - mu) / sd).values, ((te[cols] - mu) / sd).values

# desempenho das estrategias
tune = pd.read_csv(r"C:\Pesquisas\PMSP_Learnheuristic\results\de_tune_entrada289.csv")
base = pd.read_csv(r"C:\Pesquisas\PMSP_Learnheuristic\results\de_test_base_entrada289.csv")
arm_tune = tune.groupby(["fun", "method"]).lg.mean().unstack()          # funcao x arm0..arm4 (ajuste)
test_m = base.groupby(["fun", "method"]).lg.mean().unstack()           # funcao x {rand, arm0..arm4} (teste)
G = (-test_m.sub(test_m["rand"], axis=0)).drop(columns="rand")           # ganho = lg_rand - lg_arm
G = test_m["rand"].values[:, None] - test_m[[f"arm{a}" for a in range(5)]].values
G = pd.DataFrame(G, index=test_m.index, columns=range(5))
val_arm = arm_tune.idxmin(axis=1).map(lambda m: int(m[3:]))
pooled = int(arm_tune.mean(axis=0).values.argmin())
g_val = pd.Series({f: G.loc[f, val_arm[f]] for f in FUN})
g_pool = pd.Series({f: G.loc[f, pooled] for f in FUN})
print(f"validada (rotulo conhecido): media {g_val.mean():+.3f}; agrupada (sem rotulo): arm{pooled} media {g_pool.mean():+.3f}; sem Rosenbrock: validada {g_val.drop([8, 9]).mean():+.3f}, agrupada {g_pool.drop([8, 9]).mean():+.3f}")

# (1) CLASSE VISTA: kNN (k = 5) sobre as amostras de treino
def knn_predict(Zt, labels, Zq, k):
    d = ((Zq[:, None, :] - Zt[None, :, :]) ** 2).sum(-1)
    idx = np.argsort(d, axis=1)[:, :k]
    out = []
    for r in range(len(Zq)):
        out.append(np.bincount(labels[idx[r]], minlength=25).argmax())
    return np.array(out)

for k in (1, 5, 15):
    pred = knn_predict(Ztr, tr.fun.values, Zte, k)
    acc = (pred == te.fun.values).mean()
    gains = pd.Series({f: np.mean([G.loc[f, val_arm[g]] for g in pred[te.fun.values == f]]) for f in FUN})
    per_f_acc = pd.Series({f: (pred[te.fun.values == f] == f).mean() for f in FUN})
    print(f"CLASSE VISTA k={k}: acuracia do reconhecimento {acc:.3f} (menor por funcao {per_f_acc.min():.2f}); ganho medio com a estrategia da classe reconhecida {gains.mean():+.3f} "
          f"(validada {g_val.mean():+.3f}, agrupada {g_pool.mean():+.3f}); fracao do valor do rotulo recuperada {(gains.mean() - g_pool.mean()) / (g_val.mean() - g_pool.mean()):.2f}; sem Rosenbrock {gains.drop([8, 9]).mean():+.3f}")

# (2) CLASSE NAO VISTA (leave-one-function-out): vizinhos entre as outras funcoes, pelas medias de atributos
cm = pd.DataFrame(Ztr, index=tr.fun.values).groupby(level=0).mean()      # media por funcao (treino)
cm_q = pd.DataFrame(Zte, index=te.fun.values).groupby(level=0).mean()    # media por funcao (teste; so' para a consulta, sem rotulo de estrategia)
for k in (1, 3, 5):
    g_lofo, g_pool_lofo = {}, {}
    for f in FUN:
        others = [g for g in FUN if g != f]
        q = cm.loc[f].values                                               # consulta com os atributos do AJUSTE da funcao retida (nao usa o seu desempenho)
        dist = {g: float(((cm.loc[g].values - q) ** 2).sum()) for g in others}
        nn = sorted(dist, key=dist.get)[:k]
        arm = int(arm_tune.loc[nn].mean(axis=0).values.argmin())
        pool_o = int(arm_tune.loc[others].mean(axis=0).values.argmin())
        g_lofo[f], g_pool_lofo[f] = G.loc[f, arm], G.loc[f, pool_o]
    gl, gp = pd.Series(g_lofo), pd.Series(g_pool_lofo)
    d = gl - gp
    print(f"CLASSE NAO VISTA (LOFO) k={k}: ganho medio {gl.mean():+.3f} contra agrupada-sem-a-funcao {gp.mean():+.3f}; diferenca {d.mean():+.3f} (mediana {d.median():+.3f}); a favor >=0,1 em {(d >= 0.1).sum()}, contra em {(d <= -0.1).sum()}; "
          f"posto sinalizado p = {stats.wilcoxon(d).pvalue:.3f}")
