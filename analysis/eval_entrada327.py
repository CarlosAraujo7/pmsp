"""analysis/eval_entrada327.py (Entrada 327): a camada de memoria no DE. Pre-especificada. Para cada funcao, e para as oito juntas com a funcao oculta:
SCH = melhor (B, C) fixo escolhido no treino; EST = regra do estado; HIST = regra da historia (inclui os modelos do estado). Validacao cruzada externa em 5 partes por instancia, 240 execucoes de treino por funcao (e 80, para a curva).
Memoria = EST - HIST; estado = SCH - EST; em decadas de erro, positivo = ganho. 90% (t pareado sobre execucoes; nas juntas, sobre instancias).
Controle plantado: um bit oculto h por execucao soma +-0.3 decada ao custo final da melhor acao fixa C1 e -+0.3 a segunda melhor C2, e a historia (nao o estado) ganha a leitura h + N(0, 0.5). O teto e' a mesma rotina com h exato."""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from experiment.run_d_memory_entrada327 import FUNS
from pmsp import de_memory as M

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
KEYS = ("s1", "h1", "s2", "h2", "cost")


def load(fun):
    z = [np.load(p) for p in sorted(R.glob(f"entrada327_f{fun:02d}_*.npz"), key=lambda p: int(p.stem.split("_")[-1]))]
    return {k: np.concatenate([a[k] for a in z]).astype(float) for k in KEYS}


def ci(d):
    return d.mean(), stats.t.ppf(0.95, len(d) - 1) * d.std(ddof=1) / len(d) ** 0.5


def ladder(s1, h1, s2, h2, cost, train_n, seed=327):
    c = [("const", s1, s2)]
    s = c + [("ridge", s1, s2), ("trees", s1, s2)]
    h = s + [("ridge", h1, h2), ("trees", h1, h2)]
    return [M.value_cv(x, cost, train_n, seed) for x in (c, s, h)]


def planted(X, seed=327):
    r = np.random.default_rng(seed)
    n = len(X["cost"])
    h, noise = r.integers(0, 2, n), 0.5 * r.normal(size=n)
    m = X["cost"].mean(0)
    B1 = int(np.unravel_index(m.argmin(), m.shape)[0])
    C1, C2 = np.argsort(m[B1])[:2]
    cost = X["cost"].copy()
    s = np.where(h == 1, 0.3, -0.3)[:, None]
    cost[:, :, C1] += s
    cost[:, :, C2] -= s
    add = lambda z: (np.c_[X["h1"], z], np.concatenate([X["h2"], np.repeat(z[:, None, None], M.K, 1)], 2))
    st = [("const", X["s1"], X["s2"]), ("ridge", X["s1"], X["s2"])]
    vs = M.value_cv(st, cost, 240, seed)
    vh, vo = [M.value_cv(st + [("ridge", *add(z))], cost, 240, seed) for z in (h + noise, h.astype(float))]
    return vs - vh, vs - vo


if __name__ == "__main__":
    for line in (R / "entrada327_prereg_hashes.txt").read_text().splitlines()[1:]:
        h, f = line.split("  ", 1)
        d = (ROOT / f).read_bytes()
        assert h in {hashlib.md5(x).hexdigest() for x in (d, d.replace(b"\r\n", b"\n"), d.replace(b"\n", b"\r\n"))}, f"hash changed: {f}"
    rows, data = [], {f: load(f) for f in FUNS}
    for fun, X in data.items():
        assert X["cost"].shape == (300, 5, 5)
        row = dict(fun=str(fun))
        for tn, tag in ((240, ""), (80, "_80")):
            c, s, h = ladder(**X, train_n=tn)
            row["state" + tag], row["state_hw" + tag] = ci(c - s)
            row["memory" + tag], row["memory_hw" + tag] = ci(s - h)
        row["hindsight"] = (c - X["cost"].min((1, 2))).mean()
        g, o = planted(X)
        row["planted"], row["planted_hw"] = ci(g)
        row["planted_oracle"] = o.mean()
        rows.append(row)
        print({k: v if isinstance(v, str) else round(float(v), 3) for k, v in row.items()}, flush=True)
    # as oito funcoes juntas, funcao oculta: as dobras sao por instancia (as linhas da mesma instancia ficam juntas)
    base = M.folds
    n = 300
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
    T.to_csv(R / "entrada327_table.csv", index=False)
    F, Q = T[T.fun != "pooled"], T.iloc[-1]
    small = int((F.memory + F.memory_hw < 0.1).sum())
    det = int((F.planted - F.planted_hw > 0).sum())
    rec = F.planted.sum() / F.planted_oracle.sum()
    ev = [
        ("P327-1", f"functions where the memory layer is below the margin (upper 90% limit < 0.1): {small} of 8", small >= 6),
        ("P327-2", f"mean memory layer over the 8 functions: {F.memory.mean():+.3f}", F.memory.mean() < 0.1),
        ("P327-3", f"functions where the state rule beats the schedule beyond the margin: {int(((F.state > 0.1) & (F.state > F.state_hw)).sum())} of 8", int(((F.state > 0.1) & (F.state > F.state_hw)).sum()) <= 3),
        ("P327-4", f"planted memory: detected in {det} of 8, share recovered {rec:.2f}", det >= 6 and rec >= 0.5),
        ("P327-5", f"hidden function: state over the pooled schedule {Q.state:+.3f} +- {Q.state_hw:.3f}", Q.state > 0.1 and Q.state > Q.state_hw),
        ("P327-6", f"hidden function: memory {Q.memory:+.3f} +- {Q.memory_hw:.3f}", Q.memory + Q.memory_hw < 0.1),
    ]
    E = pd.DataFrame(ev, columns=["id", "observed", "held"])
    E.to_csv(R / "entrada327_predictions_eval.csv", index=False)
    pd.set_option("display.width", 220)
    print(T.round(3).to_string(index=False)); print(E.to_string(index=False))
