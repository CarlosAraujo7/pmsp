"""
analysis/eval_entrada317.py (Entrada 317, camada C2 da setima revisao): reanalise REGISTRADA das bifurcacoes da Entrada 313.
Pergunta: no DE em D = 20, uma politica Bayesiana sobre um modelo de classes latentes AJUSTADO nas execucoes de afinacao
(o analogo, no DE, do KG sobre o modelo EM do laboratorio da Entrada 308) acrescenta algo ao cronograma validado?

Modelo, por funcao, nas 10 execucoes de afinacao: cada execucao r tem os 155 valores lg dos nos da arvore de bifurcacoes
(5 de profundidade 1, 25 de profundidade 2, 125 de profundidade 3). Mistura de K classes latentes: dada a classe k, os valores
sao Gaussianos independentes com media mu[k, no] e variancia por profundidade s2[d] comum as classes (piso 0.01^2 + 1e-4).
EM com 20 partidas aleatorias (semente fixa), mantida a de maior verossimilhanca.
Politica (as tres decisoes, Bayes-otima sob o modelo ajustado, por Monte Carlo com 400 sorteios fixos):
  corte 0: A = argmin_a E[ V2(a, lg_a) ];  corte 200: B = argmin_b E[ V3(a, b, lg_ab) | posterior apos lg_a ];
  corte 400: C = argmin_c E[ lg_abc | posterior apos lg_a, lg_ab ].
K = 1 e' o controle: a politica fica sem informacao da execucao (deve reproduzir o cronograma escolhido na afinacao).
K = 2 e' o degrau com informacao da execucao. Mede-se no TESTE (20 execucoes) G = lg_SCH - lg_POL (positivo = melhor),
com meia-largura de 90% (t), contra o cronograma validado (Entrada 313, coluna pick).
Uso: python analysis/eval_entrada317.py            (dados reais)
     python analysis/eval_entrada317.py --synthetic (teste de fumaca em dados sinteticos; nao grava resultados)
"""
from pathlib import Path
import hashlib
import sys

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import logsumexp

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
MARGIN = 0.1
NS = 5
NMC = 400
SYN = "--synthetic" in sys.argv
NODES = [f"{a}" for a in range(NS)] + [f"{a}{b}" for a in range(NS) for b in range(NS)] + \
        [f"{a}{b}{c}" for a in range(NS) for b in range(NS) for c in range(NS)]
IDX = {n: i for i, n in enumerate(NODES)}
DEPTH = np.array([len(n) for n in NODES])

if not SYN and (R / "entrada317_prereg_hashes.txt").exists():
    for line in (R / "entrada317_prereg_hashes.txt").read_text().splitlines()[1:]:
        h, f = line.split("  ", 1)
        data = (ROOT / f).read_bytes()
        assert h in (hashlib.md5(data).hexdigest(), hashlib.md5(data.replace(b"\r\n", b"\n")).hexdigest(),
                     hashlib.md5(data.replace(b"\n", b"\r\n")).hexdigest()), f"hash changed: {f}"


def fit_mixture(X, K, rng, starts=20, iters=200):
    """X[r, node]. Returns (log pi[K], mu[K, nodes], s2[nodes]) of the best of `starts` EM runs."""
    n = len(X)
    best = (-np.inf, None)
    for _ in range(starts if K > 1 else 1):
        resp = rng.dirichlet(np.ones(K), size=n) if K > 1 else np.ones((n, 1))
        for _ in range(iters):
            w = resp.sum(0) + 1e-9
            mu = (resp.T @ X) / w[:, None]
            res2 = sum(resp[:, k:k + 1] * (X - mu[k]) ** 2 for k in range(K))
            s2d = {d: res2[:, DEPTH == d].sum() / (n * (DEPTH == d).sum()) + 1e-4 for d in (1, 2, 3)}
            s2 = np.array([s2d[d] for d in DEPTH])
            lpi = np.log(w / n)
            ll = lpi[None, :] - 0.5 * (((X[:, None, :] - mu[None]) ** 2) / s2 + np.log(2 * np.pi * s2)).sum(-1)
            tot = logsumexp(ll, axis=1)
            resp = np.exp(ll - tot[:, None])
        L = tot.sum()
        if L > best[0]:
            best = (L, (lpi, mu, s2))
    return best[1]


class Policy:
    def __init__(self, model, rng):
        self.lpi, self.mu, self.s2 = model
        self.K = len(self.lpi)
        self.z = rng.standard_normal(NMC)  # common normal draws for every expectation
        self.u = (rng.permutation(NMC) + 0.5) / NMC  # stratified uniforms for the class draw

    def loglik(self, node, y):
        i = IDX[node]
        return -0.5 * ((y - self.mu[:, i]) ** 2 / self.s2[i] + np.log(self.s2[i]))  # [K] (y scalar) or broadcast

    def post(self, lp):
        return lp - logsumexp(lp)

    def draws(self, node, lp):
        """NMC draws of the value at node from the predictive mixture with log posterior lp (fixed ranks and normals)."""
        k = np.searchsorted(np.cumsum(np.exp(lp)), self.u).clip(0, self.K - 1)
        i = IDX[node]
        return self.mu[k, i] + np.sqrt(self.s2[i]) * self.z

    def choose_c(self, a, b, lp):
        p = np.exp(lp)
        m = [p @ self.mu[:, IDX[f"{a}{b}{c}"]] for c in range(NS)]
        return int(np.argmin(m)), float(min(m))

    def v3(self, a, b, lp):
        """expected final lg after choosing b, before seeing lg_ab, under posterior lp (vectorised over the draws)."""
        i = IDX[f"{a}{b}"]
        ys = self.draws(f"{a}{b}", lp)
        L = lp[None, :] - 0.5 * (ys[:, None] - self.mu[None, :, i]) ** 2 / self.s2[i]
        Pp = np.exp(L - logsumexp(L, axis=1)[:, None])  # [NMC, K]
        M = self.mu[:, [IDX[f"{a}{b}{c}"] for c in range(NS)]]  # [K, NS]
        return float((Pp @ M).min(axis=1).mean())

    def choose_b(self, a, lp):
        v = [self.v3(a, b, lp) for b in range(NS)]
        return int(np.argmin(v)), float(min(v))

    def choose_a(self):
        best = (np.inf, None)
        for a in range(NS):
            ys = self.draws(f"{a}", self.lpi)
            if self.K == 1:
                v = self.choose_b(a, self.lpi)[1]
            else:
                v = float(np.mean([self.choose_b(a, self.post(self.lpi + self.loglik(f"{a}", y)))[1] for y in ys[::8]]))
            if v < best[0]:
                best = (v, a)
        return best[1]

    def run(self, A, row):
        lp = self.post(self.lpi + self.loglik(f"{A}", row[IDX[f"{A}"]]))
        B = self.choose_b(A, lp)[0]
        lp = self.post(lp + self.loglik(f"{A}{B}", row[IDX[f"{A}{B}"]]))
        C = self.choose_c(A, B, lp)[0]
        return f"{A}{B}{C}"


def load():
    if not SYN:
        B3 = pd.read_csv(R / "entrada313_bracket3.csv").drop_duplicates(["stage", "fun", "inst", "seed_i"])
        P = pd.read_csv(R / "entrada313_per_function.csv").set_index("fun")
        return B3, P
    rng = np.random.default_rng(1)
    rows, prow = [], []
    for fun in (1, 2, 3, 4):
        base = rng.normal(0, 1, len(NODES))
        shift = rng.normal(0, 1, len(NODES)) * (fun - 1)
        if fun == 4:  # positive control: the class shows at the first cut and the classes prefer different third segments
            base = np.array([-2.0 if (len(n) == 3 and n[2] == "0") else 0.0 for n in NODES])
            shift = np.array([1.0 if len(n) == 1 else (4.0 if (len(n) == 3 and n[2] == "0") else
                              (-3.0 if (len(n) == 3 and n[2] == "1") else 0.0)) for n in NODES])
        for stage, nr in (("tune", 10), ("test", 20)):
            for r in range(nr):
                cls = r % 2
                y = base + cls * shift + rng.normal(0, 0.2, len(NODES))
                rows.append(dict(fun=fun, stage=stage, inst=r, seed_i=0, **{f"lg{n}": y[i] for i, n in enumerate(NODES)}))
    B3 = pd.DataFrame(rows)
    tu = B3[B3.stage == "tune"]
    for fun, G in tu.groupby("fun"):
        m = {f"lg{n}": G[f"lg{n}"].mean() for n in NODES if len(n) == 3}
        prow.append(dict(fun=fun, pick=min(m, key=m.get), L3=0.0))
    return B3, pd.DataFrame(prow).set_index("fun")


B3, P = load()
rows = []
for fun, G in B3.groupby("fun"):
    tu, te = G[G.stage == "tune"], G[G.stage == "test"]
    Xtu = tu[[f"lg{n}" for n in NODES]].to_numpy(float)
    Xte = te[[f"lg{n}" for n in NODES]].to_numpy(float)
    ysch = te[P.loc[fun, "pick"]].to_numpy(float)
    out = dict(fun=int(fun), pick=P.loc[fun, "pick"], L3=float(P.loc[fun, "L3"]))
    for K in (1, 2):
        rng = np.random.default_rng(317_000 + 10 * int(fun) + K)
        pol = Policy(fit_mixture(Xtu, K, rng), rng)
        A = pol.choose_a()
        paths = [pol.run(A, x) for x in Xte]
        y = np.array([Xte[r, IDX[p]] for r, p in enumerate(paths)])
        d = ysch - y
        sd = d.std(ddof=1)
        hw = float(stats.t.ppf(0.95, len(d) - 1) * sd / np.sqrt(len(d))) if sd > 0 else 0.0
        out.update({f"G{K}": float(d.mean()), f"hw{K}": hw, f"A{K}": A, f"npaths{K}": len(set(paths)),
                    f"sched_path{K}": "lg" + max(set(paths), key=paths.count)})
    rows.append(out)
    print(fun, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in out.items()}, flush=True)
T = pd.DataFrame(rows)
beyond = (T.G2 > MARGIN) & (T.G2 - T.hw2 > 0)
worse = (T.G2 < -MARGIN) & (T.G2 + T.hw2 < 0)
k1_same = (T.G1.abs() <= 1e-9)
ev = [
    ("P317-1", f"K=1 control reproduces the validated schedule on test (G1 = 0) in {int(k1_same.sum())} of {len(T)}", int(k1_same.sum()) >= len(T) - 2),
    ("P317-2", f"K=2 Bayes policy beats the validated schedule beyond the margin in {int(beyond.sum())} of {len(T)}", int(beyond.sum()) <= 2),
    ("P317-3", f"mean over functions of G2 = {T.G2.mean():.3f}", abs(T.G2.mean()) <= MARGIN),
    ("P317-4", f"K=2 Bayes policy worse than the schedule beyond the margin in {int(worse.sum())} of {len(T)}", int(worse.sum()) <= 4),
]
E = pd.DataFrame(ev, columns=["id", "observed", "held"])
pd.set_option("display.width", 220)
print(T.round(3).to_string(index=False))
print(E.to_string(index=False))
print(f"\nheld {int(E.held.sum())} of {len(E)}")
if not SYN:
    T.to_csv(R / "entrada317_latent_bayes.csv", index=False)
    E.to_csv(R / "entrada317_predictions_eval.csv", index=False)
