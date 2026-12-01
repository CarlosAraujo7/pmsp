"""PILOTO (exploratorio, nao registrado): aprendiz bayesiano com estrutura no laboratorio LeadingOnes com qualidade oculta.
O aprendiz conhece a cadeia (as tabelas P(melhora) dos dois bracos em funcao do nivel, que ele observa) e a distribuicao previa de q, mas nao o q da execucao.
Modos: 0 = bayes-miope (usa a media a posteriori de P(melhora) do braco 1), 1 = Thompson (sorteia q da posteriori a cada decisao), 2 = oraculo informado (conhece q),
3 = aleatorio, 4 = bayes com sonda inicial de m decisoes no braco 1 (RLS_2)."""
import sys

import psutil

psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
sys.path.insert(0, r"C:\Pesquisas\PMSP_Learnheuristic")
import time

import numpy as np
from numba import njit

from pmsp import lo_exact as LX


@njit(cache=True)
def sim(n, T, P1, P2, qvals, qprob, nrep, seed0, mode, probe):
    out = np.zeros(nrep)
    nq = qvals.shape[0]
    for rep in range(nrep):
        np.random.seed(seed0 + rep)
        u = np.random.random()
        acc = 0.0
        qi = 0
        for z in range(nq):
            acc += qprob[z]
            if u <= acc:
                qi = z
                break
            qi = z
        qm = qvals[qi]
        u = np.random.random()
        if u <= 0.0:
            u = 1e-300
        g = int(np.floor(-np.log2(u)))
        i = g if g < n else n
        logpost = np.zeros(nq)
        for z in range(nq):
            logpost[z] = np.log(qprob[z])
        for t in range(T):
            if i >= n:
                break
            p1 = P1[i]
            p2 = P2[i]
            arm = 0
            if mode == 2:
                v = qm * p2
                if v > 1.0:
                    v = 1.0
                arm = 1 if v > p1 else 0
            elif mode == 3:
                arm = 1 if np.random.random() < 0.5 else 0
            else:
                mx = logpost[0]
                for z in range(1, nq):
                    if logpost[z] > mx:
                        mx = logpost[z]
                s = 0.0
                post = np.zeros(nq)
                for z in range(nq):
                    post[z] = np.exp(logpost[z] - mx)
                    s += post[z]
                for z in range(nq):
                    post[z] /= s
                if mode == 1:
                    uu = np.random.random()
                    cum = 0.0
                    zq = nq - 1
                    for z in range(nq):
                        cum += post[z]
                        if uu <= cum:
                            zq = z
                            break
                    v = qvals[zq] * p2
                    if v > 1.0:
                        v = 1.0
                    arm = 1 if v > p1 else 0
                else:
                    ev = 0.0
                    for z in range(nq):
                        v = qvals[z] * p2
                        if v > 1.0:
                            v = 1.0
                        ev += post[z] * v
                    arm = 1 if ev > p1 else 0
                    if mode == 4 and t < probe:
                        arm = 1
            if arm == 0:
                pt = p1
            else:
                pt = qm * p2
                if pt > 1.0:
                    pt = 1.0
            y = np.random.random() < pt
            if arm == 1 and mode != 2 and mode != 3:
                for z in range(nq):
                    pz = qvals[z] * p2
                    if pz > 1.0:
                        pz = 1.0
                    if pz < 1e-12:
                        pz = 1e-12
                    if pz > 1.0 - 1e-12:
                        pz = 1.0 - 1e-12
                    logpost[z] += np.log(pz) if y else np.log(1.0 - pz)
            if y:
                u = np.random.random()
                if u <= 0.0:
                    u = 1e-300
                g = int(np.floor(-np.log2(u)))
                j = i + 1 + g
                i = j if j < n else n
        out[rep] = 100.0 * i / n
    return out


def main():
    qvals = np.array([0.3, 1.0, 3.0])
    qprob = np.full(3, 1.0 / 3.0)
    cells = {"X40": (100, 4000), "XN200": (200, 16000), "X400": (400, 64000), "X800": (800, 256000)}
    nrep = {"X40": 4000, "XN200": 3000, "X400": 1500, "X800": 600}
    for name, (n, T) in cells.items():
        Pimp, Pnw = LX.tables(n, [1, 2])
        P1, P2 = np.ascontiguousarray(Pimp[0]), np.ascontiguousarray(Pimp[1])
        t0 = time.perf_counter()
        res = {}
        for mode, label, probe in ((3, "random", 0), (2, "oracle_informed", 0), (0, "bayes_myopic", 0), (1, "thompson", 0), (4, "bayes+probe(n)", n)):
            x = sim(n, T, P1, P2, qvals, qprob, nrep[name], 7_000_000 + n, mode, probe)
            res[label] = (x.mean(), x.std(ddof=1) / np.sqrt(len(x)))
        rnd, orc = res["random"][0], res["oracle_informed"][0]
        print(f"--- {name} (n={n}, T={T}, runs={nrep[name]}), {time.perf_counter() - t0:.0f}s")
        for k, (m, se) in res.items():
            cap = (m - rnd) / (orc - rnd) if orc > rnd else float("nan")
            print(f"  {k:18s} mean {m:7.2f} (se {se:.2f})  capture of the informed headroom {cap:6.3f}")



if __name__ == "__main__":
    main()
