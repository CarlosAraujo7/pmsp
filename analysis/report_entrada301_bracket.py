"""
analysis/report_entrada301_bracket.py (Entrada 301, Ciclo 64: potencial de dois lados no DE)
==========================================================================================
Le results/entrada301_bracket.csv e, por funcao (unidade de inferencia; 30 execucoes de teste por funcao):
  V      log-erro medio de teste da politica de dois segmentos VALIDADA por funcao: (A*, B*) que minimiza a media de ajuste (instancias 1-5) de lg[A, B];
  U      media de teste do minimo por execucao, min_{A,B} lg[A, B] (retrospectivo, limite superior de qualquer politica de dois segmentos, inclusive adaptativa);
  Lo     media de teste da melhor (A, B) POR INSTANCIA escolhida em duas sementes e avaliada na terceira (validacao cruzada, tres dobras);
  SF     a politica OFFLINE COM REALIMENTACAO DE ESTADO: primeiro segmento A*, e B escolhido pelo estado em s: k-NN (k = 5) nas caracteristicas padronizadas do estado em s das execucoes de ajuste da mesma
         funcao, prevendo lg[A*, B] (media dos vizinhos) e escolhendo o menor;
  F*     a melhor estrategia FIXA validada por funcao (lg[A, A]).
Potencial de dois lados: limite superior Phi_up = V - U e limite inferior Phi_lo = V - Lo (em decadas; positivo = ha' o que ganhar). Avalia as previsoes registradas em results/entrada301_predictions.csv.
Saidas: results/entrada301_per_function.csv, entrada301_predictions_eval.csv, entrada301_report.txt.
Uso: python -m analysis.report_entrada301_bracket
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results"
NS = 5
MARGIN = 0.1
FEATS = ["s", "ldiv", "lspr", "imp", "stag"]


def lg_cols(df):
    return np.stack([np.stack([df[f"lg{A}{B}"].to_numpy(float) for B in range(NS)], axis=1) for A in range(NS)], axis=1)   # [rows, A, B]


def knn_choice(Xtr, Ytr, Xte, k=5):
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    a, b = (Xtr - mu) / sd, (Xte - mu) / sd
    out = np.zeros(len(Xte), int)
    for j, x in enumerate(b):
        d = ((a - x) ** 2).sum(1)
        nn = np.argsort(d, kind="stable")[:min(k, len(a))]
        out[j] = int(np.argmin(Ytr[nn].mean(0)))
    return out


def main():
    df = pd.read_csv(R / "entrada301_bracket.csv")
    rows = []
    for fun, g in df.groupby("fun"):
        tr, te = g[g.stage == "tune"], g[g.stage == "test"]
        Ltr, Lte = lg_cols(tr), lg_cols(te)
        mtr = Ltr.mean(0)
        A, B = np.unravel_index(int(np.argmin(mtr)), mtr.shape)
        Af = int(np.argmin(np.diag(mtr)))
        V = float(Lte[:, A, B].mean())
        Fst = float(Lte[:, Af, Af].mean())
        U = float(Lte.reshape(len(te), -1).min(1).mean())
        lo = []
        for inst, gi in te.groupby("inst"):
            Li = lg_cols(gi)
            for j in range(len(gi)):
                other = np.delete(np.arange(len(gi)), j)
                m = Li[other].mean(0)
                a2, b2 = np.unravel_index(int(np.argmin(m)), m.shape)
                lo.append(Li[j, a2, b2])
        Lo = float(np.mean(lo))
        Xtr = tr[[f"f{A}_{c}" for c in FEATS]].to_numpy(float)
        Xte = te[[f"f{A}_{c}" for c in FEATS]].to_numpy(float)
        ch = knn_choice(Xtr, Ltr[:, A, :], Xte)
        SFv = Lte[np.arange(len(te)), A, ch]
        SF = float(SFv.mean())
        d = Lte[:, A, B] - SFv                                                    # positive = state feedback better
        rows.append(dict(fun=fun, A=int(A), B=int(B), V=V, fixed_validated=Fst, U=U, Lo=Lo, SF=SF, phi_up=V - U, phi_lo=V - Lo, sf_gain=float(d.mean()),
                         sf_gain_hw90=float(1.6448536269514722 * d.std(ddof=1) / np.sqrt(len(d))), sf_share_B_changed=float(np.mean(ch != B)), schedule_gain_over_fixed=Fst - V, n_test=len(te)))
    P = pd.DataFrame(rows)
    P.to_csv(R / "entrada301_per_function.csv", index=False)
    ev = []

    def add(pid, ok, detail):
        ev.append(dict(id=pid, holds=bool(ok), detail=detail))
    add("P301-1", int((P.phi_up > MARGIN).sum()) >= 18, f"phi_up > 0.1 in {int((P.phi_up > MARGIN).sum())} of 24")
    add("P301-2", int((P.phi_lo < MARGIN).sum()) >= 20, f"phi_lo < 0.1 in {int((P.phi_lo < MARGIN).sum())} of 24")
    add("P301-3", 0.2 <= float(P.phi_up.mean()) <= 1.5, f"mean phi_up = {P.phi_up.mean():.3f}")
    add("P301-4", int((P.sf_gain.abs() <= MARGIN).sum()) >= 18, f"|SF - V| <= 0.1 in {int((P.sf_gain.abs() <= MARGIN).sum())} of 24")
    share = float(P.sf_gain.sum() / P.phi_up.sum())
    add("P301-5", share < 0.25, f"share of the upper bound realised by the state-feedback policy = {share:.3f}")
    add("P301-6", int((P.phi_up >= P.phi_lo - 1e-12).sum()) == 24, f"phi_up >= phi_lo in {int((P.phi_up >= P.phi_lo - 1e-12).sum())} of 24 (sanity)")
    E = pd.DataFrame(ev)
    E.to_csv(R / "entrada301_predictions_eval.csv", index=False)
    lines = ["Entrada 301 (potencial de dois lados no DE, politicas de dois segmentos, s = 500) -- relatorio registrado", "",
             P.round(3).to_string(index=False), "",
             f"medias sobre funcoes: phi_lo {P.phi_lo.mean():.3f}, phi_up {P.phi_up.mean():.3f}, ganho da realimentacao de estado {P.sf_gain.mean():.3f}, ganho da politica de dois segmentos sobre a fixa validada {P.schedule_gain_over_fixed.mean():.3f}",
             f"medianas: phi_lo {P.phi_lo.median():.3f}, phi_up {P.phi_up.median():.3f}", "",
             f"Previsoes: {int(E.holds.sum())} de {len(E)} se confirmam", E.to_string(index=False)]
    (R / "entrada301_report.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    sys.exit(main())
