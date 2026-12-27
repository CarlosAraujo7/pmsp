"""analysis/rev10_paired_random.py (POST HOC, decima revisao): aprendizes menos a escolha aleatoria no DE D=20, pareado por funcao; intervalos individuais e simultaneos (maxT, troca de sinal)."""
import pandas as pd,numpy as np
from scipy import stats
R="results/";KEY=["stage","fun","inst","seed_i"]
A=pd.read_csv(R+"entrada314_learners.csv").drop_duplicates(KEY);B=pd.read_csv(R+"entrada316_ctx20.csv").drop_duplicates(KEY)
L=["ql_std","ql_rt","ucb","pg","pm","ap","etc"]+[c for c in B.columns if "|" in c]
M=A.merge(B[KEY+[c for c in B.columns if "|" in c]],on=KEY);M=M[M.stage=="test"]
F=M.groupby("fun")[L+["rand"]].mean()
D=(-F[L]).add(F["rand"],axis=0)           # ganho sobre aleatorio
n=len(F);m=D.mean();se=D.std(ddof=1)/n**.5;t=stats.t.ppf(.95,n-1)
X=pd.DataFrame(dict(gain=m,hw=t*se,p=2*stats.t.sf(abs(m/se),n-1))).sort_values("gain",ascending=False)
# maxT simultaneo (troca de sinal por funcao)
r=np.random.default_rng(0);Z=(D-m).values;mx=[]
for _ in range(20000):
    s=r.choice([-1,1],n)[:,None]*Z;mx.append(np.abs(s.mean(0)/(s.std(0,ddof=1)/n**.5)).max())
c=np.quantile(mx,.9);X["hw_sim"]=c*se
X.to_csv(R+"rev10_paired_random.csv");print(X.round(2).to_string());print("crit",c)
print("ind behind",((X.gain+X.hw)<0).sum(),"sim behind",((X.gain+X.hw_sim)<0).sum(),"ahead",((X.gain-X.hw)>0).sum())
T=pd.read_csv(R+"entrada322_table.csv");e=T[T.delta==.9].set_index("arm").efficiency
k=[f"{a}|{c}" for a in L[:7] for c in("success","log_incumbent","rel_incumbent")]
g=[X.gain[a.split("|")[0] if a.endswith("|success") else a] for a in k]
print("21 cfg",stats.spearmanr([e[a] for a in k],g))
b=lambda a,f:max(f(a,c) for c in("success","log_incumbent","rel_incumbent"))
print("7 best",stats.spearmanr([b(a,lambda a,c:e[f"{a}|{c}"]) for a in L[:7]],[b(a,lambda a,c:X.gain[a if c=="success" else f"{a}|{c}"]) for a in L[:7]]))
