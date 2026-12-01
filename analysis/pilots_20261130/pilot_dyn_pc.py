import json

import numpy as np
import pandas as pd

R = r"C:\Pesquisas\PMSP_Learnheuristic\results"
g = pd.read_csv(R + r"\de_pc_grid_tune_entrada294.csv")
lad = pd.read_csv(R + r"\de_pc_ladder_tune_entrada294.csv")
single = g.groupby(["fun", "spec"]).lg.mean().groupby("fun").min()
sched = pd.Series({f: lad[(lad.fun == f) & lad.spec.str.startswith('["sched"')].groupby("spec").lg.mean().min() for f in range(1, 25)})
mix = pd.Series({f: lad[(lad.fun == f) & lad.spec.str.startswith('["mix"')].groupby("spec").lg.mean().min() for f in range(1, 25)})
H = (single - sched).reindex(range(1, 25))
Hm = (single - mix).reindex(range(1, 25))
print("PARAMETROS, folga dinamica no ajuste (melhor par - melhor cronograma, decadas; vies de selecao para cima): media %.3f, mediana %.3f, funcoes >= 0,1: %d; maior %.2f (f%d)" % (H.mean(), H.median(), (H >= 0.1).sum(), H.max(), H.idxmax()))
print("   mistura: media %.3f, funcoes >= 0,1: %d" % (Hm.mean(), (Hm >= 0.1).sum()))
print(H.round(2).to_dict())
# estrategias (Entrada 293, ajuste)
tl = pd.read_csv(R + r"\de_ladder_tune_entrada293.csv")
arm = pd.read_csv(R + r"\de_tune_entrada289.csv").groupby(["fun", "method"]).lg.mean().unstack()
s1 = arm.min(axis=1)
sch = pd.Series({f: tl[(tl.fun == f) & tl.spec.str.startswith('["sched"')].groupby("spec").lg.mean().min() for f in range(1, 25)})
H2 = (s1 - sch).reindex(range(1, 25))
print("ESTRATEGIAS, folga dinamica no ajuste: media %.3f, mediana %.3f, funcoes >= 0,1: %d" % (H2.mean(), H2.median(), (H2 >= 0.1).sum()))
print("correlacao de Spearman entre as folgas dinamicas de parametros e de estrategias, por funcao: %.2f" % pd.concat([H, H2], axis=1).corr(method="spearman").iloc[0, 1])
