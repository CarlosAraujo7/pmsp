"""
analysis/de_bound_fixedA_entrada306b.py (Entrada 306b, POST HOC: camada B2 do plano da quinta revisao cega)
=========================================================================================================
O limite superior da Entrada 301 (politicas de dois segmentos no DE, 25 continuacoes por execucao com numeros aleatorios comuns) e' a media, nas execucoes de teste, do MELHOR dos 25 resultados da
execucao: clarividente nos DOIS segmentos. Os revisores o leem como otimista (maldicao do vencedor). Ele e' um limite valido, mas frouxo: nenhuma politica que nao ve o futuro escolhe o primeiro segmento A
pela execucao (nada foi observado antes da geracao 0). Limite mais apertado e ainda valido para QUALQUER politica da familia (A fixo ou sorteado, B escolhido pelo estado na troca):
    E[Y] >= min_A E[min_B Y_AB]          (Y = log10 do erro final; menor e' melhor)
Estimado com min_A das medias de teste (a selecao em 5 medias puxa o limite para baixo, logo o potencial estimado fica CONSERVADOR, isto e', maior). Versao cruzada: A escolhido nas execucoes de afinacao
(instancias 1-5) e avaliado no teste (6-15). A clarividencia restante e' a do segundo segmento (B pelo ruido depois da troca), que so' continuacoes replicadas do mesmo ponto de bifurcacao removeriam.
Intervalos de 90%: bootstrap por instancia de teste (2000 reamostragens, semente 306).
Entrada: results/entrada301_bracket.csv, entrada301_per_function.csv. Saida: results/entrada306b_de_bound.csv e o resumo no terminal.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results"
MARGIN = 0.1
LG = np.array([[f"lg{a}{b}" for b in range(5)] for a in range(5)]).ravel()


def bounds(Yte, Ytu, V):
    """Yte, Ytu: [execucoes, A, B]. Devolve (phi_up_25, phi_up_fixedA, phi_up_fixedA_crossfit, A_test, A_tune)."""
    U25 = Yte.min(axis=(1, 2)).mean()
    per_A = Yte.min(axis=2).mean(axis=0)
    A_te = int(np.argmin(per_A))
    A_tu = int(np.argmin(Ytu.min(axis=2).mean(axis=0)))
    return V - U25, V - per_A[A_te], V - per_A[A_tu], A_te, A_tu


def main():
    B = pd.read_csv(R / "entrada301_bracket.csv")
    P = pd.read_csv(R / "entrada301_per_function.csv").set_index("fun")
    rng = np.random.default_rng(306)
    rows = []
    for f, g in B.groupby("fun"):
        te, tu = g[g.stage == "test"], g[g.stage == "tune"]
        Yte = te[LG].to_numpy().reshape(-1, 5, 5)
        Ytu = tu[LG].to_numpy().reshape(-1, 5, 5)
        V = float(P.loc[f, "V"])
        p25, pA, pAcf, A_te, A_tu = bounds(Yte, Ytu, V)
        assert abs(p25 - P.loc[f, "phi_up"]) < 1e-9, f  # reproduces Entry 301
        inst = te.inst.to_numpy()
        ui = np.unique(inst)
        bs = []
        for _ in range(2000):
            pick = rng.choice(ui, size=len(ui), replace=True)
            idx = np.concatenate([np.nonzero(inst == i)[0] for i in pick])
            # the validated value V is held fixed (it is the reference); only the bound is resampled
            bs.append(bounds(Yte[idx], Ytu, V)[1])
        lo, hi = np.percentile(bs, [5, 95])
        rows.append(dict(fun=int(f), V=V, phi_up_25=p25, phi_up_fixedA=pA, phi_up_fixedA_lo90=lo, phi_up_fixedA_hi90=hi, phi_up_fixedA_crossfit=pAcf,
                         A_test=A_te, A_tune=A_tu, validated_A=int(P.loc[f, "A"])))
    D = pd.DataFrame(rows)
    D.to_csv(R / "entrada306b_de_bound.csv", index=False)
    pd.set_option("display.width", 220)
    print(D.round(3).to_string(index=False))
    for c in ("phi_up_25", "phi_up_fixedA", "phi_up_fixedA_crossfit"):
        print(f"{c:24s} above the margin: {int((D[c] > MARGIN).sum()):2d} of 24; zero: {int((D[c].abs() < 1e-9).sum()):2d}; mean {D[c].mean():.3f}; max {D[c].max():.2f}")
    print("fixed-A bound with its 90% interval wholly above the margin:", int((D.phi_up_fixedA_lo90 > MARGIN).sum()), "functions:", D.fun[D.phi_up_fixedA_lo90 > MARGIN].tolist())


if __name__ == "__main__":
    main()
