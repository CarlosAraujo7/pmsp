"""
pmsp/lo_threshold.py (Entrada 329): dois aprendizes do laboratorio com o processo e a prior verdadeiros.
  mode 0  regra de limiar (TR): joga o RLS_2 no nivel i enquanto a probabilidade a posteriori de ele ser o melhor operador em i for >= 1/n (Proposicao 6: perde O(log n) niveis);
  mode 1  Thompson: sorteia q da posteriori a cada passo e joga o melhor operador para o q sorteado.
Mesmos sorteios de q e do nivel inicial de lo_ctx._init. Devolve final (% de n) e o numero de decisoes no RLS_2.
"""
import numpy as np
from numba import njit

from . import lo_ctx as LC


@njit(cache=True)
def sim(mode, n, T, P1, P2, qvals, qprob, nrep, seed0):
    final, n2 = np.zeros(nrep), np.zeros(nrep)
    nz = qvals.shape[0]
    lw, w, pz = np.zeros(nz), np.zeros(nz), np.zeros(nz)
    for rep in range(nrep):
        np.random.seed(seed0 + rep)
        qm, i = LC._init(n, qvals, qprob)
        for z in range(nz):
            lw[z] = np.log(qprob[z])
        dirty = True
        pb = 0.0
        for t in range(T):
            if i >= n:
                break
            if dirty:
                mx = lw.max()
                s = 0.0
                for z in range(nz):
                    w[z] = np.exp(lw[z] - mx)
                    s += w[z]
                pb = 0.0
                for z in range(nz):
                    pz[z] = min(1.0 - 1e-12, qvals[z] * P2[i])
                    if pz[z] > P1[i]:
                        pb += w[z] / s
                dirty = False
            a = pb * n >= 1.0 if mode == 0 else np.random.random() < pb      # Thompson: P(o q sorteado prefere o RLS_2) = pb
            if a:
                n2[rep] += 1.0
                y = np.random.random() < min(1.0, qm * P2[i])
                for z in range(nz):
                    lw[z] += np.log(max(pz[z], 1e-300)) if y else np.log(1.0 - pz[z])
                dirty = True
            else:
                y = np.random.random() < P1[i]
            if y:
                i = LC._jump(i, n)
                dirty = True
        final[rep] = 100.0 * i / n
    return final, n2
