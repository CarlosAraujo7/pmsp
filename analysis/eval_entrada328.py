"""analysis/eval_entrada328.py (Entrada 328). Pre-especificada: a camada de memoria no DE quando o primeiro terco experimenta as cinco estrategias.
Mesma rotina da Entrada 327 (constante, ridge, arvores; validacao externa em 5 partes; 240 execucoes de treino). Controle: o da Entrada 327b (duas melhores acoes igualadas em media, bit +-0.3, leitura com ruido 0.5, 3 sorteios).
Liquido = custo medio da melhor continuacao fixa com o primeiro terco na estrategia 0 (Entrada 327, mesmas instancias e sementes) menos o da regra da historia com exploracao; positivo = explorar compensou."""
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.eval_entrada327 import ci, ladder
from analysis.eval_entrada327 import load as load327
from analysis.lo_sens_entrada327b import sens
from experiment.run_c_active_entrada328 import FUNS
from pmsp import de_memory as M

R = Path(__file__).resolve().parents[1] / "results"
KEYS = ("s1", "h1", "s2", "h2", "cost")


def load(fun):
    z = [np.load(p) for p in sorted(R.glob(f"entrada328_f{fun:02d}_*.npz"), key=lambda p: int(p.stem.split("_")[-1]))]
    return {k: np.concatenate([a[k] for a in z]).astype(float) for k in KEYS}


if __name__ == "__main__":
    rows, data = [], {f: load(f) for f in FUNS}
    n = 300
    for fun, X in data.items():
        assert X["cost"].shape == (n, 5, 5)
        c, s, h = ladder(**X, train_n=240)
        row = dict(fun=str(fun))
        row["state"], row["state_hw"] = ci(c - s)
        row["memory"], row["memory_hw"] = ci(s - h)
        O = load327(fun)
        c0 = M.value_cv([("const", O["s1"], O["s2"])], O["cost"], 240, 327)
        row["net"], row["net_hw"] = ci(c0 - h)
        row["explore_const"], row["explore_const_hw"] = ci(c0 - c)
        g = [ci(sens(X, 0.3, k)[0]) for k in range(3)]
        row["planted"], row["planted_detected"] = np.mean([a for a, _ in g]), sum(a - b > 0 for a, b in g)
        rows.append(row)
        print({k: v if isinstance(v, str) else round(float(v), 3) for k, v in row.items()}, flush=True)
    base = M.folds
    M.folds = lambda m, k, seed: np.repeat(base(n, k, seed)[None], len(FUNS), 0).ravel() if m == n * len(FUNS) else base(m, k, seed)
    P = {k: np.concatenate([data[f][k] for f in FUNS]) for k in KEYS}
    c, s, h = ladder(**P, train_n=240 * len(FUNS))
    M.folds = base
    av = lambda d: ci(d.reshape(len(FUNS), n).mean(0))
    row = dict(fun="pooled")
    row["state"], row["state_hw"] = av(c - s)
    row["memory"], row["memory_hw"] = av(s - h)
    rows.append(row)
    T = pd.DataFrame(rows)
    T.to_csv(R / "entrada328_table.csv", index=False)
    F, Q = T[T.fun != "pooled"], T.iloc[-1]
    small, det = int((F.memory + F.memory_hw < 0.1).sum()), int((F.planted_detected >= 2).sum())
    ev = [
        ("P328-1", f"planted memory (0.3 decades) detected in at least 2 of 3 draws: {det} of 8 functions", det >= 6),
        ("P328-2", f"functions where the memory layer is below the margin: {small} of 8", small >= 5),
        ("P328-3", f"mean memory layer over the 8 functions: {F.memory.mean():+.3f}", F.memory.mean() < 0.1),
        ("P328-4", f"net value of exploring in the first third: {F.net.mean():+.3f}", F.net.mean() < 0),
        ("P328-5", f"hidden function: memory {Q.memory:+.3f} +- {Q.memory_hw:.3f}", Q.memory + Q.memory_hw < 0.1),
    ]
    E = pd.DataFrame(ev, columns=["id", "observed", "held"])
    E.to_csv(R / "entrada328_predictions_eval.csv", index=False)
    pd.set_option("display.width", 220)
    print(T.round(3).to_string(index=False)); print(E.to_string(index=False))
