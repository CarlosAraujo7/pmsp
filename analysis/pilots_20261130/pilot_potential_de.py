"""PILOTO (exploratorio): potencial de valor do aprendizado no DE (selecao de estrategia). Para cada funcao: (a) a estrategia validada por funcao (escolhida no ajuste), avaliada no teste; (b) o 'informado por instancia'
com validacao cruzada nas sementes (a estrategia da instancia e' escolhida pelas medias de 2 sementes e avaliada na terceira; media das 3 rotacoes): LIMITE INFERIOR do que um aprendiz que descobrisse a melhor estrategia de
cada instancia poderia somar ao conhecimento de classe. Potencial = lg(validada) - lg(informado), em decadas (positivo = ha' o que aprender dentro da execucao)."""
import sys

import psutil

psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
import numpy as np
import pandas as pd
from scipy import stats

R = r"C:\Pesquisas\PMSP_Learnheuristic\results"
tune = pd.read_csv(R + r"\de_tune_entrada289.csv")
base = pd.read_csv(R + r"\de_test_base_entrada289.csv")
arm_tune = tune.groupby(["fun", "method"]).lg.mean().unstack()
val_arm = arm_tune.idxmin(axis=1)
arms = [f"arm{a}" for a in range(5)]
rows = []
for f in range(1, 25):
    d = base[(base.fun == f) & base.method.isin(arms)]
    piv = d.pivot_table(index=["inst", "seed_i"], columns="method", values="lg")          # (inst, seed) x arms
    insts = sorted(d.inst.unique())
    lg_val = d[d.method == val_arm[f]].lg.mean()
    # informado por instancia, validacao cruzada nas sementes
    ev = []
    for inst in insts:
        m = piv.loc[inst]                                                    # 3 sementes x 5 arms
        for held in m.index:
            train = m.drop(index=held).mean(axis=0)
            pick = train.idxmin()
            ev.append(m.loc[held, pick])
    lg_inf = float(np.mean(ev))
    # melhor estrategia unica no teste (retrospectiva, para referencia de folga de classe)
    lg_best_cls = d.groupby("method").lg.mean().min()
    rows.append(dict(fun=f, lg_val=lg_val, lg_inf=lg_inf, lg_best_class=lg_best_cls, potential=lg_val - lg_inf, class_regret=lg_val - lg_best_cls))
P = pd.DataFrame(rows).set_index("fun")
print(P.round(3).to_string())
print()
print("potencial (decadas): media %.3f, mediana %.3f, funcoes com >= 0,1: %d, com <= -0,1: %d; sem f8, f9: media %.3f" % (P.potential.mean(), P.potential.median(), (P.potential >= 0.1).sum(), (P.potential <= -0.1).sum(), P.potential.drop([8, 9]).mean()))
print("sinal posto p = %.4f" % stats.wilcoxon(P.potential).pvalue)
print("comparacao: ganho medio da validada sobre o aleatorio +1.143; dos 14 aprendizes ajustados: -0.05 a -1.50")
