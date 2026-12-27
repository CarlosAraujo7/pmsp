"""O teto 8n quebra o KG em bloco em n grande? Falhas seguidas ate' desistir / (n ln n), no nivel 0, com teto 8n e com teto n ln n * C. c=0.4, prior uniforme {.3,1,3}."""
import numpy as np
from math import lgamma
qa=np.array([.3,1.,3.])
def wants(n,F,H,cap):
    p2=2*qa/n;p1=1/n                      # taxas no nivel 0, n grande
    lw=F*np.log1p(-p2);w=np.exp(lw-lw.max());w/=w.sum()
    mu=(w*p2).sum()
    if mu>p1:return True
    m=1
    while m<=min(H,cap):
        k=np.arange(0,int(m*p2[-1]+10*np.sqrt(m*p2[-1])+15));k=k[k<=m]
        lb=np.array([lgamma(m+1)-lgamma(a+1)-lgamma(m-a+1) for a in k])
        J=np.exp(lb[:,None]+k[:,None]*np.log(p2)+(m-k[:,None])*np.log1p(-p2))*w
        E=np.maximum(J.sum(1)*p1,(J*p2).sum(1)).sum()
        if (H-m)*(E-p1)>m*(p1-mu):return True
        m*=2
    return False
def giveup(n,capf):
    T=int(.4*n*n);lo,hi=0,int(4*n*np.log(n))
    while hi-lo>max(1,n//200):
        mid=(lo+hi)//2
        if wants(n,mid,T-mid,capf(n)):lo=mid
        else:hi=mid
    return hi
for n in (100,400,1600,6400,25600,102400,10**6):
    a,b=giveup(n,lambda n:8*n),giveup(n,lambda n:n*n)
    print(n,"cap8n F/n=%.2f F/(n ln n)=%.3f n*P1(giveup)=%.2f | sem teto F/n=%.2f F/(n ln n)=%.3f n*P=%.3f"%(a/n,a/n/np.log(n),n*np.exp(-2*a/n),b/n,b/n/np.log(n),n*np.exp(-2*b/n)),flush=True)
