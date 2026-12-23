"""
experiment/run_drift_learners_entrada312.py (Entrada 312)
=========================================================
Quanto da camada do historico com qualidade oculta que deriva (Entrada 311) os aprendizes captam? Mesmas 9 celulas da Entrada 311
(verdade multiplicativa, c = 0.4, n em {100, 200, 400}, lambda em {0, 2, 8}); 20.000 execucoes por aprendiz e celula, sementes de
teste 5.000.000 + r (mesmo z e nivel iniciais entre aprendizes). Captura = (L - S) / (B - S), com S e B exatos da Entrada 311;
meia-largura de 90% = 1.645 dp / sqrt(R) / (B - S). No maximo 2 workers, prioridade BelowNormal.
"""
from __future__ import annotations

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
R = ROOT / "results"
NS, LAMS, C, NREP, SEED = (100, 200, 400), (0.0, 2.0, 8.0), 0.4, 20000, 5_000_000


def low_priority():
    try:
        import psutil
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except Exception:
        pass


def run_job(job):
    low_priority()
    n, lam = job
    from pmsp import lo_drift_learn as DL
    from pmsp import lo_exact as LX
    T = int(round(C * n * n))
    Pimp, _ = LX.tables(n, (1, 2), q1=1.0)
    P1, P2 = Pimp[0].copy(), Pimp[1].copy()
    Q = np.array([0.3, 1.0, 3.0])
    E = json.loads((R / f"entrada311_n{n}_lam{lam:g}.json").read_text())
    S, B, O = E["S"], E["B"], E["O"]
    rows = []
    for name, ag in DL.AGENTS.items():
        m = DL.sim_drift(n, T, P1, P2, Q, lam / T, ag, NREP, SEED)
        mu, sd = float(m.mean()), float(m.std(ddof=1))
        hw = 1.645 * sd / np.sqrt(NREP)
        rows.append(dict(n=n, lam=lam, learner=name, mean=mu, hw=hw, S=S, B=B, O=O,
                         capture=(mu - S) / (B - S), capture_hw=hw / (B - S), net_vs_S=mu - S))
    (R / f"entrada312_n{n}_lam{lam:g}.json").write_text(json.dumps(rows, indent=1))
    return rows


def main():
    jobs = sorted([(n, lam) for n in NS for lam in LAMS], key=lambda j: -j[0])
    with Pool(2, initializer=low_priority) as pool:
        for rows in pool.imap_unordered(run_job, jobs):
            r0 = rows[0]
            print(f"n={r0['n']} lam={r0['lam']:g}: " + "  ".join(f"{r['learner']} {r['capture']:+.2f}" for r in rows), flush=True)


if __name__ == "__main__":
    main()
