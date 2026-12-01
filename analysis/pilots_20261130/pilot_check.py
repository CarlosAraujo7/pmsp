import sys

import psutil

psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
sys.path.insert(0, r"C:\Pesquisas\PMSP_Learnheuristic")
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))     # pilot_bayes.py is in the same folder
import numpy as np
import pandas as pd

import pilot_bayes
ns = {'sim': pilot_bayes.sim, 'LX': pilot_bayes.LX}
sim, LX = ns["sim"], ns["LX"]

ex = pd.read_csv(r"C:\Pesquisas\PMSP_Learnheuristic\results\entrada292_lo_exact.csv").set_index("cell").loc["X40"]
print("exact X40: rand %.3f, dyn_informed %.3f, sched %.3f" % (ex.rand, ex.dyn_informed, ex.sched))
n, T = 100, 4000
Pimp, Pnw = LX.tables(n, [1, 2])
P1, P2 = np.ascontiguousarray(Pimp[0]), np.ascontiguousarray(Pimp[1])
qvals = np.array([0.3, 1.0, 3.0])
qprob = np.full(3, 1.0 / 3.0)
for mode, lab in ((3, "random"), (2, "oracle_informed")):
    x = sim(n, T, P1, P2, qvals, qprob, 60000, 9_100_000, mode, 0)
    print(f"{lab:16s} mean {x.mean():.3f} se {x.std(ddof=1) / np.sqrt(len(x)):.3f}")
