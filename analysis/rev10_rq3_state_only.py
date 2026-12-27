"""analysis/rev10_rq3_state_only.py (POST HOC, decima revisao): o rotulo da sonda do RQ3 lido so do estado (diversidade, dispersao, estagnacao) contra todas as leituras. Dados das Entradas 297 e 298, K=100."""
import pandas as pd,numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from scipy import stats
R="results/";tu=pd.read_csv(R+"de_probe_tune_entrada297.csv");te=pd.read_csv(R+"de_probe_fresh_entrada298.csv")
K=100;f=lambda d:d[(d.probe=="fixed")&(d.K==K)];tu,te=f(tu),f(te);print(len(tu),len(te),sorted(tu.K.unique()))
lg=[f"lg{a}" for a in range(5)];C=tu.groupby("fun")[lg].mean()
pooled=C.mean().idxmin()
def go(x):
    m=LDA(solver="lsqr",shrinkage=.1).fit((tu[x]-tu[x].mean())/tu[x].std(),tu.fun)
    P=m.predict_proba((te[x]-tu[x].mean())/tu[x].std());a=(P@C.loc[m.classes_].values).argmin(1)
    v=te[lg].values[np.arange(len(te)),a];acc=(m.classes_[P.argmax(1)]==te.fun).mean()
    g=pd.Series(te[pooled].values-v,index=te.fun.values).groupby(level=0).mean()
    return acc,g
A,ga=go(["s","ldiv","lspr","imp","stag"])
for n,x in (("todas",["s","ldiv","lspr","imp","stag"]),("estado: div, disp, estagn",["ldiv","lspr","stag"]),("estado: div, disp",["ldiv","lspr"])):
    acc,g=go(x);d=ga-g;print(n,round(acc,3),"ganho",round(g.mean(),3),"todas menos esta %.3f +- %.3f"%(d.mean(),1.714*d.std(ddof=1)/24**.5))
