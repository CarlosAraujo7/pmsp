"""
analysis/eval_entrada315.py (Entrada 315, camada B1 da setima revisao): reanalise REGISTRADA das bifurcacoes da Entrada 313.
Pergunta: no DE em D = 20, a informacao da execucao (o estado observado nos cortes) acrescenta algo alem do tempo?
Degrau offline com realimentacao de estado, por funcao, com tudo escolhido nas execucoes de AFINACAO (10) e avaliado no TESTE (20):
  A = a primeira estrategia do cronograma validado (Entrada 313, coluna pick);
  no corte 200: B = B1 se lg_A <= th1, senao B2;   no corte 400: C = C1 se lg_AB <= th2, senao C2;
  (B1, B2, th1) e (C1, C2, th2) por busca exaustiva na afinacao (limiares nos pontos medios dos valores observados, mais "sempre um");
  a regra do corte 400 e' ajustada nas execucoes de afinacao seguindo a regra do corte 200 ja' escolhida.
Mede-se, no teste, SF - SCH (ganho do degrau de estado sobre o cronograma validado; positivo = melhor) com meia-largura de 90% (t).
Limite de retrospecto da informacao alem do tempo: HB = media no teste de lg_SCH - min_C lg_{A B* C} com o prefixo do cronograma
(melhor terceiro segmento por execucao, em retrospecto), e o nulo de ruido do mesmo maximo (deslocamentos centrados como na 313).
"""
from pathlib import Path
import hashlib

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
MARGIN = 0.1
if (R / "entrada315_prereg_hashes.txt").exists():
    for line in (R / "entrada315_prereg_hashes.txt").read_text().splitlines()[1:]:
        h, f = line.split("  ", 1)
        data = (ROOT / f).read_bytes()
        assert h in (hashlib.md5(data).hexdigest(), hashlib.md5(data.replace(b"\r\n", b"\n")).hexdigest(),
                     hashlib.md5(data.replace(b"\n", b"\r\n")).hexdigest()), f"hash changed: {f}"
NS = 5
B3 = pd.read_csv(R / "entrada313_bracket3.csv").drop_duplicates(["stage", "fun", "inst", "seed_i"])
P = pd.read_csv(R / "entrada313_per_function.csv").set_index("fun")


def thresholds(x):
    u = np.unique(x)
    return [-np.inf] + list((u[:-1] + u[1:]) / 2) + [np.inf]


def fit_rule(state, outcomes):
    """state[r], outcomes[r, k] (lg of choosing k). Best (k1, k2, th): k1 if state <= th else k2. Returns rule and fitted mean."""
    best = (np.inf, None)
    for th in thresholds(state):
        lo = state <= th
        for k1 in range(NS):
            for k2 in range(NS):
                v = np.where(lo, outcomes[:, k1], outcomes[:, k2]).mean()
                if v < best[0] - 1e-12:
                    best = (v, (k1, k2, th))
    return best[1]


def apply_rule(rule, state):
    k1, k2, th = rule
    return np.where(state <= th, k1, k2)


rows = []
for fun, G in B3.groupby("fun"):
    tu, te = G[G.stage == "tune"].reset_index(drop=True), G[G.stage == "test"].reset_index(drop=True)
    pick = P.loc[fun, "pick"]
    A, Bs = int(pick[2]), int(pick[3])
    # cut 200: choose B from lg_A
    outB = np.stack([np.array([min(tu.loc[r, f"lg{A}{b}{c}"] for c in range(NS)) for r in range(len(tu))]) for b in range(NS)], axis=1)
    # the B rule is fitted against the best continuation available after it, then C is fitted given the chosen B
    r1 = fit_rule(tu[f"lg{A}"].to_numpy(), outB)
    b_tu = apply_rule(r1, tu[f"lg{A}"].to_numpy())
    s2 = np.array([tu.loc[r, f"lg{A}{b_tu[r]}"] for r in range(len(tu))])
    outC = np.array([[tu.loc[r, f"lg{A}{b_tu[r]}{c}"] for c in range(NS)] for r in range(len(tu))])
    r2 = fit_rule(s2, outC)
    # test
    b_te = apply_rule(r1, te[f"lg{A}"].to_numpy())
    s2t = np.array([te.loc[r, f"lg{A}{b_te[r]}"] for r in range(len(te))])
    c_te = apply_rule(r2, s2t)
    ysf = np.array([te.loc[r, f"lg{A}{b_te[r]}{c_te[r]}"] for r in range(len(te))])
    ysch = te[pick].to_numpy()
    d = ysch - ysf
    hw = float(stats.t.ppf(0.95, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))) if d.std(ddof=1) > 0 else 0.0
    Y = np.stack([te[f"lg{A}{Bs}{c}"].to_numpy() for c in range(NS)], axis=1)
    HB = float((ysch - Y.min(axis=1)).mean())
    Y0 = np.maximum(Y - Y.mean(axis=0) + ysch.mean(), -8.0)
    HB0 = float((ysch - Y0.min(axis=1)).mean())
    rows.append(dict(fun=fun, pick=pick, rule1=str(r1[:2]), rule2=str(r2[:2]), SF_minus_SCH=float(d.mean()), hw=hw,
                     lo=float(d.mean()) - hw, HB=HB, HB_null=HB0, HB_net=HB - HB0, L3=float(P.loc[fun, "L3"])))
T = pd.DataFrame(rows)
T.to_csv(R / "entrada315_state_feedback.csv", index=False)
beyond = (T.SF_minus_SCH > MARGIN) & (T.lo > 0)
worse = (T.SF_minus_SCH < -MARGIN) & (T.SF_minus_SCH + T.hw < 0)
ev = [
    ("P315-1", f"state-feedback beats the validated schedule beyond the margin in {int(beyond.sum())} of 24", int(beyond.sum()) <= 2),
    ("P315-2", f"mean over functions of SF - SCH = {T.SF_minus_SCH.mean():.3f}", abs(T.SF_minus_SCH.mean()) <= MARGIN),
    ("P315-3", f"hindsight third-segment bound net of the noise null > margin in {int((T.HB_net > MARGIN).sum())} of 24", int((T.HB_net > MARGIN).sum()) <= 4),
]
E = pd.DataFrame(ev, columns=["id", "observed", "held"])
E.to_csv(R / "entrada315_predictions_eval.csv", index=False)
pd.set_option("display.width", 220)
print(T.round(3).to_string(index=False))
print(f"\nworse beyond margin: {int(worse.sum())}")
print(E.to_string(index=False))
print(f"\nheld {int(E.held.sum())} of {len(E)}")
