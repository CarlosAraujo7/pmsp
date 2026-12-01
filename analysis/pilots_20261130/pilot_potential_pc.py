"""PILOTO (exploratorio, com os dados de AJUSTE do Ciclo 59, antes de ver o teste): potencial de heterogeneidade por instancia no controle de parametros (12 pares (F, CR)).
Validacao cruzada nas sementes dos DOIS lados: a escolha de classe (o melhor par para a funcao inteira) e a escolha por instancia (o melhor par de cada instancia) sao feitas com 2 sementes e avaliadas na terceira.
Potencial_het = lg(escolha de classe) - lg(escolha por instancia), em decadas (positivo = ha' o que aprender por instancia). Mesmo calculo para as 5 estrategias (dados de ajuste da Entrada 289)."""
import psutil

psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
import json

import numpy as np
import pandas as pd
from scipy import stats

R = r"C:\Pesquisas\PMSP_Learnheuristic\results"


def potential(df, key_col, keys):
    """df: colunas fun, inst, seed_i, <key_col>, lg; keys: lista das escolhas. Devolve DataFrame por funcao."""
    rows = []
    for f, d in df.groupby("fun"):
        piv = d.pivot_table(index=["inst", "seed_i"], columns=key_col, values="lg")[keys]       # (inst, seed) x escolhas
        insts = sorted(piv.index.get_level_values(0).unique())
        seeds = sorted(piv.index.get_level_values(1).unique())
        cls, ins = [], []
        for held in seeds:
            train = piv[piv.index.get_level_values(1) != held]
            test = piv[piv.index.get_level_values(1) == held]
            cls_pick = train.mean(axis=0).idxmin()
            cls.append(test[cls_pick].mean())
            for inst in insts:
                pick = train.loc[inst].mean(axis=0).idxmin()
                ins.append(test.loc[inst][pick].iloc[0])
        rows.append(dict(fun=f, lg_class=np.mean(cls), lg_inst=np.mean(ins)))
    P = pd.DataFrame(rows).set_index("fun")
    P["potential"] = P.lg_class - P.lg_inst
    return P


def show(name, P):
    print(f"{name}: potencial_het media {P.potential.mean():+.3f} mediana {P.potential.median():+.3f}; funcoes >= 0,1: {(P.potential >= 0.1).sum()}; <= -0,1: {(P.potential <= -0.1).sum()}; "
          f"maior {P.potential.max():+.2f} (f{int(P.potential.idxmax())}); posto sinalizado p = {stats.wilcoxon(P.potential).pvalue:.3f}")


g = pd.read_csv(R + r"\de_pc_grid_tune_entrada294.csv")
g["pair"] = g.spec.map(lambda s: json.loads(s)[1])
Ppc = potential(g, "pair", list(range(12)))
show("PARAMETROS (12 pares, ajuste, 5 instancias x 3 sementes)", Ppc)
print(Ppc.round(3).T.to_string())
t = pd.read_csv(R + r"\de_tune_entrada289.csv")
Pst = potential(t, "method", [f"arm{a}" for a in range(5)])
show("ESTRATEGIAS (5 estrategias, ajuste, 5 instancias x 3 sementes)", Pst)
