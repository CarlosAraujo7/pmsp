"""R6-B2 (post hoc, sixth blind review): noise-only calibration of the DE two-segment upper bound.

Entry 301 bounds the potential beyond the validated policy by phi_up = V - mean_runs min_{A,B} Y_AB
(Y = log10 final error, lower is better; 25 continuations per run with common random numbers).
The minimum of 25 noisy outcomes is optimistic even when no policy is better than another
(winner's curse). Noise-only null: shift every policy so that its test mean equals V,
    Y0_AB = Y_AB - mean(Y_AB) + V,
clipped at the error floor (log10 1e-8 = -8, below which no outcome can lie), which keeps the within-run correlation of the 25 continuations (common random numbers) and removes
every true difference in means. phi_null = V - mean_runs min Y0 is the part of phi_up that noise
alone produces. The debiased bound is phi_up - phi_null (still an upper bound in expectation only
approximately: it subtracts the selection bias of a family with equal means, which is the largest
bias for a given covariance up to the usual max-of-Gaussians argument; reported as a diagnostic).
Same for the fixed-A bound of Entry 306b. 90% intervals by bootstrap over test instances.
Inputs: results/entrada301_bracket.csv, entrada301_per_function.csv. Output: results/r6b2_de_bound_null.csv.
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
MARGIN = 0.1
FLOOR = -8.0   # log10 of the error floor 1e-8: no outcome can be below it
LG = np.array([[f"lg{a}{b}" for b in range(5)] for a in range(5)]).ravel()


def stats(Y, V):
    m = Y.mean(axis=0)                      # [5,5] policy means
    Y0 = np.maximum(Y - m + V, FLOOR)       # equal-mean null with the same covariance, clipped at the error floor
    up = V - Y.min(axis=(1, 2)).mean()
    nul = V - Y0.min(axis=(1, 2)).mean()
    perA = Y.min(axis=2).mean(axis=0)
    upA = V - perA.min()
    nulA = V - Y0.min(axis=2).mean(axis=0).min()
    return up, nul, up - nul, upA, nulA, upA - nulA


def main():
    B = pd.read_csv(R / "entrada301_bracket.csv")
    P = pd.read_csv(R / "entrada301_per_function.csv").set_index("fun")
    rng = np.random.default_rng(6202)
    rows = []
    for f, g in B.groupby("fun"):
        te = g[g.stage == "test"]
        Y = te[LG].to_numpy().reshape(-1, 5, 5)
        V = float(P.loc[f, "V"])
        up, nul, deb, upA, nulA, debA = stats(Y, V)
        assert abs(up - P.loc[f, "phi_up"]) < 1e-9
        inst = te.inst.to_numpy(); ui = np.unique(inst)
        bs = []
        for _ in range(2000):
            pick = rng.choice(ui, size=len(ui), replace=True)
            idx = np.concatenate([np.nonzero(inst == i)[0] for i in pick])
            s = stats(Y[idx], V)
            bs.append((s[2], s[5]))
        bs = np.array(bs)
        rows.append(dict(fun=int(f), V=V, phi_up=up, phi_null=nul, phi_debiased=deb,
                         deb_lo90=np.percentile(bs[:, 0], 5), deb_hi90=np.percentile(bs[:, 0], 95),
                         phi_up_fixedA=upA, phi_null_fixedA=nulA, phi_debiased_fixedA=debA,
                         debA_lo90=np.percentile(bs[:, 1], 5), debA_hi90=np.percentile(bs[:, 1], 95)))
    D = pd.DataFrame(rows)
    D.to_csv(R / "r6b2_de_bound_null.csv", index=False)
    pd.set_option("display.width", 220)
    print(D.round(3).to_string(index=False))
    print(f"\nabove the margin: raw {int((D.phi_up > MARGIN).sum())}, debiased {int((D.phi_debiased > MARGIN).sum())}, "
          f"debiased with 90% lower end > margin {int((D.deb_lo90 > MARGIN).sum())}; "
          f"fixed A: raw {int((D.phi_up_fixedA > MARGIN).sum())}, debiased {int((D.phi_debiased_fixedA > MARGIN).sum())}")
    print(f"null share of the raw bound where raw > margin: {(D.phi_null / D.phi_up)[D.phi_up > MARGIN].median():.2f} (median)")
    print(f"max debiased: {D.phi_debiased.max():.2f} (f{int(D.loc[D.phi_debiased.idxmax(), 'fun'])})")


if __name__ == "__main__":
    main()
