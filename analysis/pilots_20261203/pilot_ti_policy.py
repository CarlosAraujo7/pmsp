"""Exploratory pilot (NOT registered), 2026-12-03: the best OFFLINE policy of type (t, i) for the hidden-quality laboratory.

Question raised by the third blind review (referee 4): the structure-aware learners know the process and a prior over q; the offline rungs of the paper are a time-based schedule and (in the exact ladder) the
myopic policy under the class-mean tables. A closed-loop OFFLINE policy that depends on the elapsed time AND the level, pi[t, i] = P(play RLS_2), may carry information about q (the level reached at time t
is informative) without any in-run learning. How much of the gain of Thompson and Bayes does it capture?

Method: the value of a (t, i)-policy under a fixed q is exact (forward distribution); the objective J(pi) = mean over q in {0.3, 1, 3} of E_q[final level] is multilinear in the entries pi[t, i], and its gradient is
computed by one forward pass (distributions d_t) and one backward pass (values V_t):  dJ/dpi[t, i] = sum_q w_q d^q_t(i) (P2^q(i) - P1(i)) (W^q_{t+1}(i) - V^q_{t+1}(i)),  with W(i) = E[V(min(n, i + 1 + G))].
Projected gradient ascent with backtracking, started from the best time-based schedule.

Usage: python analysis/pilots_20261203/pilot_ti_policy.py check      (finite-difference check of the gradient, small instance)
       python analysis/pilots_20261203/pilot_ti_policy.py run X10|X25|X40|X60
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from pmsp import lo_exact as LX  # noqa: E402

QV = (0.3, 1.0, 3.0)
CELLS = {"X10": (100, 1000), "X25": (100, 2500), "X40": (100, 4000), "X60": (100, 6000), "XN200": (200, 16000)}


def tables_q(n):
    out = []
    for q in QV:
        Pimp, _ = LX.tables(n, (1, 2), q1=q)
        out.append((Pimp[0], Pimp[1]))                          # P1 (RLS_1), P2 (RLS_2 times q)
    return out


def forward_store(n, T, P0, P1, pi):
    d = LX.initial_distribution(n)
    D = np.zeros((T + 1, n + 1))
    D[0] = d
    for t in range(T):
        p = (1.0 - pi[t]) * P0 + pi[t] * P1
        p[n] = 0.0
        up = d * p
        d = d - up + LX._spread(n, up[:n])
        D[t + 1] = d
    return D


def kernel(V, n):
    """W(i) = E[V(min(n, i+1+G))], i < n (P(G >= g) = 2^-g); W(n) = V(n). Recursion W(i) = 0.5 (V(i+1) + W(i+1)), W(n-1) = V(n)."""
    x = np.empty(n)
    x[0] = V[n]
    x[1:] = 0.5 * V[n - np.arange(1, n)]
    R = lfilter([1.0], [1.0, -0.5], x)
    W = np.empty(n + 1)
    W[:n] = R[::-1]
    W[n] = V[n]
    return W


def value_and_grad(n, T, tabs, pi, w):
    J = 0.0
    G = np.zeros_like(pi)
    for (P0, P1), wq in zip(tabs, w):
        D = forward_store(n, T, P0, P1, pi)
        V = 100.0 * np.arange(n + 1) / n
        J += wq * float((D[T] * V).sum())
        for t in range(T - 1, -1, -1):
            W = kernel(V, n)
            diff = W - V
            G[t] += wq * D[t] * (P1 - P0) * diff
            p = (1.0 - pi[t]) * P0 + pi[t] * P1
            p[n] = 0.0
            V = V + p * diff
            V[n] = 100.0
    G[:, n] = 0.0
    return J, G


def value_only(n, T, tabs, pi, w):
    J = 0.0
    for (P0, P1), wq in zip(tabs, w):
        D = forward_store(n, T, P0, P1, pi)
        J += wq * float((D[T] * (100.0 * np.arange(n + 1) / n)).sum())
    return J


def check():
    n, T = 12, 40
    tabs = tables_q(n)
    w = np.full(3, 1 / 3)
    rng = np.random.default_rng(0)
    pi = rng.random((T, n + 1))
    J, G = value_and_grad(n, T, tabs, pi, w)
    for (t, i) in [(0, 0), (5, 3), (20, 7), (39, 11), (10, 2)]:
        e = 1e-6
        a = pi.copy(); a[t, i] += e
        b = pi.copy(); b[t, i] -= e
        fd = (value_only(n, T, tabs, a, w) - value_only(n, T, tabs, b, w)) / (2 * e)
        print(f"grad[{t},{i}] analytic {G[t, i]: .6e}  finite-difference {fd: .6e}")
    # the objective of a time schedule equals the exact module's value
    pis = np.zeros((T, n + 1)); pis[:15, :] = 1.0
    ref = float(np.mean([LX.value(n, LX.forward(n, T, np.vstack([P0, P1]), LX.pol_switch_time(2, n, 1, 0, 15))) for (P0, P1) in tabs]))
    print("schedule value: mine", value_only(n, T, tabs, pis, w), " exact module", ref)


def run(cell, iters=400):
    n, T = CELLS[cell]
    tabs = tables_q(n)
    w = np.full(3, 1 / 3)
    ex = None
    import pandas as pd
    E = pd.concat([pd.read_csv(ROOT / "results" / f) for f in ("entrada292_lo_exact.csv", "entrada292b_lo_exact.csv", "entrada295_lo_exact.csv")]).drop_duplicates("cell").set_index("cell")
    r = E.loc[cell]
    a1, a2, s = int(r.sched_a1), int(r.sched_a2), int(r.sched_s)
    pi = np.zeros((T, n + 1))
    pi[:s, :] = 1.0 if a1 == 1 else 0.0
    pi[s:, :] = 1.0 if a2 == 1 else 0.0
    J0 = value_only(n, T, tabs, pi, w)
    print(f"{cell}: n={n} T={T}  schedule (a1={a1}, a2={a2}, s={s}): {J0:.3f}  (exact sched {r.sched:.3f}); class-mean myopic {r.dyn_class:.3f}; informed {r.dyn_informed:.3f}", flush=True)
    t0 = time.time()
    J, G = value_and_grad(n, T, tabs, pi, w)
    eta = 0.5
    for it in range(iters):
        g = G / (np.abs(G).max() + 1e-300)
        while True:
            new = np.clip(pi + eta * g, 0.0, 1.0)
            Jn = value_only(n, T, tabs, new, w)
            if Jn > J + 1e-12:
                break
            eta *= 0.5
            if eta < 1e-9:
                break
        if eta < 1e-9:
            break
        pi, J = new, Jn
        eta = min(eta * 1.5, 1.0)
        J, G = value_and_grad(n, T, tabs, pi, w)
        if it % 20 == 0:
            print(f"  it {it:3d}  J = {J:.4f}  eta = {eta:.4f}  {time.time() - t0:.0f}s", flush=True)
    print(f"{cell}: best (t, i)-policy found {J:.3f}  (schedule {J0:.3f}; informed oracle {r.dyn_informed:.3f}); share of the schedule-oracle gap captured: {(J - J0) / (r.dyn_informed - J0):.3f}")
    np.save(ROOT / "results" / "_scratch_probe" / f"ti_policy_{cell}.npy", pi)


if __name__ == "__main__":
    try:
        import psutil
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except Exception:
        pass
    if sys.argv[1] == "check":
        check()
    else:
        run(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 400)
