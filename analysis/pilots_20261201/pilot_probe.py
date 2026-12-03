"""Exploratory pilot (NOT registered; training instances 1-5 only): can the hidden class (the BBOB function) be read from the feedback of a
short probe of the run itself, well enough to choose the continuation strategy better than the class-agnostic (pooled) choice?

Design.  Probe = K generations in which the strategy changes every generation in balanced blocks of five (a random permutation of the five strategies
per block), so the probe is itself the random control.  Observables (none uses f_opt): the mean success rate of each strategy, the log ratio of the
diversity, the log ratio of the fitness spread (median minus best), the relative improvement of the incumbent and the stagnation share.  After the probe the
state is forked and every continuation strategy B in 0..4 is run to T = 1000 (paired evaluation: a learner that picks B from the probe features gets
exactly the final error of the forked run B).

Usage:  python analysis/pilots_20261201/pilot_probe.py gen   [--workers 4]   -> results/_scratch_probe/pilot_probe_runs.csv
        python analysis/pilots_20261201/pilot_probe.py eval                  -> leave-one-instance-out evaluation
"""
from __future__ import annotations

import argparse
import copy
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from pmsp import de_host as DH  # noqa: E402

OUT = ROOT / "results" / "_scratch_probe"
T, NP, D = 1000, 100, 10
KS = (50, 100, 200)
FUNS = list(range(1, 25))
TUNE_INST = [1, 2, 3, 4, 5]
N_SEED = 3
SEED0 = 96_000_000
FEATS = ["s0", "s1", "s2", "s3", "s4", "ldiv", "lspr", "imp", "stag"]


def _feats(sa, ra, best0, med0, best, med, div0, div, bests):
    s = [float(np.mean(ra[sa == a])) for a in range(5)]
    spr0 = max(med0 - best0, 1e-300)
    spr = max(med - best, 1e-300)
    imp = (best0 - best) / spr0
    bs = np.asarray(bests[-21:], float)
    stag = float(np.mean(np.diff(bs) >= 0)) if len(bs) > 1 else 0.0                  # share of the last 20 generations without a new incumbent
    return s + [float(np.log10(max(div / div0, 1e-12))), float(np.log10(max(spr / spr0, 1e-12))), float(imp), stag]


def one(args):
    fun, inst, si = args
    seed = SEED0 + 1000 * fun + 10 * inst + si
    f, fopt = DH.bbob(fun, inst)
    rng = np.random.default_rng(seed)
    pop = rng.uniform(DH.LOW, DH.HIGH, size=(NP, D))
    fit = np.asarray(f(pop), dtype=float)
    srng = np.random.default_rng(seed + 31_337)
    best0, med0 = float(fit.min()), float(np.median(fit))
    div0 = float(pop.std(axis=0).mean() / DH.STD0)
    sa, ra, bests = [], [], []
    rows = []
    t = 0
    for K in KS:
        while t < K:
            if t % 5 == 0:
                perm = srng.permutation(5)
            a = int(perm[t % 5])
            r = DH.generation(pop, fit, a, rng, f)
            sa.append(a)
            ra.append(r)
            bests.append(float(fit.min()))
            t += 1
        x = _feats(np.asarray(sa), np.asarray(ra), best0, med0, float(fit.min()), float(np.median(fit)), div0,
                   float(pop.std(axis=0).mean() / DH.STD0), bests)
        row = dict(fun=fun, inst=inst, seed_i=si, K=K, **dict(zip(FEATS, x)))
        for B in range(5):
            p2, f2, r2 = pop.copy(), fit.copy(), copy.deepcopy(rng)
            for _ in range(T - K):
                DH.generation(p2, f2, B, r2, f)
            row[f"lg{B}"] = float(np.log10(max(f2.min() - fopt, DH.FLOOR)))
        rows.append(row)
    return rows


def init():
    try:
        import psutil
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except Exception:
        pass


def gen(workers):
    init()
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(fu, ins, si) for fu in FUNS for ins in TUNE_INST for si in range(N_SEED)]
    t0 = time.time()
    rows = []
    with Pool(workers, initializer=init) as pool:
        for i, r in enumerate(pool.imap_unordered(one, jobs, chunksize=1)):
            rows += r
            if (i + 1) % 30 == 0:
                print(f"{i + 1}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "pilot_probe_runs.csv", index=False)
    print("done", time.time() - t0)


# ----------------------------------------------------------------------------------------------------------- evaluation
class LDA:
    def __init__(self, shrink=0.2):
        self.shrink = shrink

    def fit(self, X, y):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        Z = (X - self.mu) / self.sd
        self.cl = np.unique(y)
        self.M = np.array([Z[y == c].mean(0) for c in self.cl])
        R = np.vstack([Z[y == c] - self.M[i] for i, c in enumerate(self.cl)])
        S = R.T @ R / max(len(R) - len(self.cl), 1)
        S = (1 - self.shrink) * S + self.shrink * np.eye(S.shape[0]) * np.trace(S) / S.shape[0]
        self.P = np.linalg.inv(S + 1e-6 * np.eye(S.shape[0]))
        return self

    def post(self, X):
        Z = (X - self.mu) / self.sd
        d = Z[:, None, :] - self.M[None, :, :]
        ll = -0.5 * np.einsum("nci,ij,ncj->nc", d, self.P, d)
        ll -= ll.max(1, keepdims=True)
        p = np.exp(ll)
        return p / p.sum(1, keepdims=True)


def evaluate(d, K, shrink=0.2, feats=FEATS):
    d = d[d.K == K].reset_index(drop=True)
    out = []
    for hold in TUNE_INST:
        tr, te = d[d.inst != hold], d[d.inst == hold]
        lda = LDA(shrink).fit(tr[feats].to_numpy(float), tr.fun.to_numpy())
        G = np.array([[tr[tr.fun == c][f"lg{B}"].mean() for B in range(5)] for c in lda.cl])           # class x continuation
        pool = int(np.argmin(G.mean(0)))
        lab = G.argmin(1)
        P = lda.post(te[feats].to_numpy(float))
        Bhat = (P @ G).argmin(1)                                                                       # Bayes decision on the posterior
        Bmap = G[P.argmax(1)].argmin(1)
        from sklearn.linear_model import Ridge
        from sklearn.neighbors import KNeighborsRegressor
        Ytr = tr[[f"lg{B}" for B in range(5)]].to_numpy(float)
        Ztr, Zte = (tr[feats].to_numpy(float) - lda.mu) / lda.sd, (te[feats].to_numpy(float) - lda.mu) / lda.sd
        Bdir = Ridge(alpha=3.0).fit(Ztr, Ytr).predict(Zte).argmin(1)                                    # class-free: predict the five continuation values directly
        Bknn = KNeighborsRegressor(n_neighbors=7, weights="distance").fit(Ztr, Ytr).predict(Zte).argmin(1)
        ci = {c: i for i, c in enumerate(lda.cl)}
        for j, (_, r) in enumerate(te.iterrows()):
            L = np.array([r[f"lg{B}"] for B in range(5)])
            out.append(dict(fun=r.fun, hold=hold, acc=float(lda.cl[P[j].argmax()] == r.fun), bayes=L[Bhat[j]], mapd=L[Bmap[j]], direct=L[Bdir[j]], knn=L[Bknn[j]],
                            pooled=L[pool], label=L[lab[ci[r.fun]]], rnd=L.mean(), best=L.min()))
    o = pd.DataFrame(out).groupby("fun").mean(numeric_only=True)
    return o


def report():
    d = pd.read_csv(OUT / "pilot_probe_runs.csv")
    print("per-continuation final lg, mean over everything:", [round(d[f"lg{B}"].mean(), 3) for B in range(5)])
    for K in KS:
        for sh in (0.1, 0.3):
            o = evaluate(d, K, sh)
            m = o.mean()
            L = m.pooled - m.label
            print(f"K={K:3d} shrink={sh}: acc={m.acc:.2f}  gain over random-B (decades): pooled {m.rnd - m.pooled:+.3f}  bayes {m.rnd - m.bayes:+.3f}  MAP {m.rnd - m.mapd:+.3f}  direct {m.rnd - m.direct:+.3f}  knn {m.rnd - m.knn:+.3f}"
                  f"  label {m.rnd - m.label:+.3f}  hindsight-best {m.rnd - m.best:+.3f}"
                  f" | label value {L:+.3f}  efficiency: bayes {(m.pooled - m.bayes) / L if abs(L) > 1e-9 else float('nan'):+.2f} direct {(m.pooled - m.direct) / L if abs(L) > 1e-9 else float('nan'):+.2f}")
    o = evaluate(d, 100, 0.3)
    print(o.round(2).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["gen", "eval"])
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    gen(a.workers) if a.what == "gen" else report()
