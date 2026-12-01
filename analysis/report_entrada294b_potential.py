"""
analysis/report_entrada294b_potential.py (Entrada 294b, Ciclo 59: previsao baseada no POTENCIAL, registrada ANTES de ler o teste)
================================================================================================================================
O potencial de uma funcao para o aprendizado online e' medido SO' com dados de AJUSTE (instancias 1-5), antes de qualquer aprendiz:
  P_het(f)  heterogeneidade por instancia, com validacao cruzada nas sementes dos dois lados: a escolha de classe (o melhor par para a funcao inteira) e a escolha por instancia (o melhor par de cada instancia) sao feitas com
            2 sementes e avaliadas na terceira; P_het = lg(escolha de classe) - lg(escolha por instancia), em decadas (positivo = ha' o que aprender por instancia);
  P_dyn(f)  folga dinamica: (media de lg do melhor par estatico) - (media de lg do melhor dos 18 cronogramas), em decadas (vies de selecao para cima);
  Phi(f) = max(0, P_het) + max(0, P_dyn).
Previsoes N12-N15 sobre o TESTE (results/entrada294_gains.csv, escrito por analysis/report_entrada294_de_pc.py): a adaptacao (jDE, JADE, SHADE) so' deveria ganhar do par validado onde Phi e' grande.
Escreve results/entrada294b_report.txt, entrada294b_potential.csv e entrada294b_predictions.csv. Uso: python -m analysis.report_entrada294b_potential
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results"
FUNS = list(range(1, 25))
THR = 0.1
ADAPT = ["jde", "jade", "shade"]


def het_potential(grid):
    """P_het por funcao a partir dos dados de ajuste dos 12 pares (colunas fun, inst, seed_i, spec, lg)."""
    g = grid.copy()
    g["pair"] = g.spec.map(lambda s: json.loads(s)[1])
    out = {}
    for f, d in g.groupby("fun"):
        piv = d.pivot_table(index=["inst", "seed_i"], columns="pair", values="lg")
        insts = sorted(piv.index.get_level_values(0).unique())
        seeds = sorted(piv.index.get_level_values(1).unique())
        cls, ins = [], []
        for held in seeds:
            train = piv[piv.index.get_level_values(1) != held]
            test = piv[piv.index.get_level_values(1) == held]
            cls.append(test[train.mean(axis=0).idxmin()].mean())
            for inst in insts:
                pick = train.loc[inst].mean(axis=0).idxmin()
                ins.append(float(test.loc[inst][pick].iloc[0]))
        out[f] = float(np.mean(cls) - np.mean(ins))
    return pd.Series(out).reindex(FUNS)


def dyn_headroom(grid, lad):
    single = grid.groupby(["fun", "spec"]).lg.mean().groupby("fun").min()
    sched = pd.Series({f: lad[(lad.fun == f) & lad.spec.str.startswith('["sched"')].groupby("spec").lg.mean().min() for f in FUNS})
    return (single - sched).reindex(FUNS)


def main():
    grid = pd.read_csv(R / "de_pc_grid_tune_entrada294.csv")
    lad = pd.read_csv(R / "de_pc_ladder_tune_entrada294.csv")
    G = pd.read_csv(R / "entrada294_gains.csv", index_col=0)
    Ph, Pd = het_potential(grid), dyn_headroom(grid, lad)
    Phi = Ph.clip(lower=0) + Pd.clip(lower=0)
    pot = pd.DataFrame({"P_het": Ph, "P_dyn": Pd, "Phi": Phi})
    pot.to_csv(R / "entrada294b_potential.csv")
    diff = {k: G[k] - G["val_single"] for k in ADAPT}
    F0 = Phi < THR
    lines = [f"potencial no ajuste: P_het media {Ph.mean():+.3f} (mediana {Ph.median():+.3f}; >= 0,1 em {int((Ph >= THR).sum())} funcoes); P_dyn media {Pd.mean():+.3f} ({int((Pd >= THR).sum())} funcoes >= 0,1); "
             f"Phi >= 0,1 em {int((Phi >= THR).sum())} funcoes; funcoes com Phi < 0,1: {int(F0.sum())}"]
    for k in ADAPT:
        lines.append(f"{k:6s} menos par validado: media {diff[k].mean():+.3f}; nas funcoes de Phi < 0,1: media {diff[k][F0].mean():+.3f}, >= 0,1 em {int((diff[k][F0] >= THR).sum())}; nas de Phi >= 0,1: media {diff[k][~F0].mean():+.3f}, >= 0,1 em {int((diff[k][~F0] >= THR).sum())}")
    P = []

    def add(pid, prob, text, ok, detail):
        P.append(dict(id=pid, prob=prob, text=text, ok=int(bool(ok)), detail=detail))

    mean_d = {k: float(diff[k].mean()) for k in ADAPT}
    add("N12", 0.80, "nenhuma das tres regras adaptativas (jDE, JADE, SHADE) tem ganho medio pelo menos 0,10 decada acima do par validado", all(v < THR for v in mean_d.values()), "; ".join(f"{k} {v:+.3f}" for k, v in mean_d.items()))
    n_f0 = int(F0.sum())
    cnt13 = int((diff["shade"][F0] >= THR).sum())
    add("N13", 0.70, "nas funcoes de Phi < 0,1 do ajuste, o SHADE passa o par validado em pelo menos 0,1 decada em no maximo 25% delas", cnt13 <= int(np.floor(0.25 * n_f0)), f"{cnt13} de {n_f0}")
    rho = float(stats.spearmanr(Phi.values, diff["shade"].values).statistic)
    add("N14", 0.60, "a correlacao de Spearman entre o potencial Phi do ajuste e (SHADE menos par validado) no teste e' pelo menos +0,20", (not np.isnan(rho)) and rho >= 0.20, f"{rho:+.3f}")
    n15 = int((diff["shade"] > Phi + 0.15).sum())
    add("N15", 0.70, "o SHADE passa o par validado por mais do que Phi + 0,15 decada em no maximo 3 das 24 funcoes (o potencial limita o ganho)", n15 <= 3, f"{n15} funcoes")
    lines.append("\n===== PREVISOES (potencial) =====")
    for p in P:
        lines.append(f"{p['id']:3s} ({int(round(100 * p['prob']))}%) {'OK  ' if p['ok'] else 'FALHOU'}  {p['text']}\n        {p['detail']}")
    lines.append(f"\nprevisoes confirmadas: {sum(p['ok'] for p in P)} de {len(P)}; probabilidade esperada: {sum(p['prob'] for p in P):.1f}")
    (R / "entrada294b_report.txt").write_text("\n".join(lines), encoding="utf-8")
    pd.DataFrame(P).to_csv(R / "entrada294b_predictions.csv", index=False)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
