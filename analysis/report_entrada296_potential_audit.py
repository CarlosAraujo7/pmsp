"""
analysis/report_entrada296_potential_audit.py (Entrada 296, Ciclo 60, Fase 2: o potencial do aprendizado em todos os hospedeiros)
===================================================================================================================================
REANALISE de dados existentes (nenhuma execucao nova). Para cada celula de cada hospedeiro:
  potencial Phi        o que ha' para aprender ALEM do melhor competidor offline (o referencial e' o do competidor): no laboratorio e' EXATO (oraculo informado menos o cronograma validado, pontos de n); no DE com estrategias o competidor e' o
                       CRONOGRAMA (que ja' captura a folga dinamica), entao Phi = max(0, P_het), a heterogeneidade por instancia com validacao cruzada nas sementes dos dois lados, medida SO' nos dados de ajuste (decadas); no DE com parametros o
                       competidor e' a distribuicao estatica validada, entao Phi = max(0, P_het) + max(0, P_dyn), com P_dyn = melhor par estatico menos melhor cronograma de pares (ajuste); no escalonamento Phi = max(0, folga com validacao
                       cruzada - ganho da validada), em pontos percentuais (as celulas de P||Cmax com folga: 24 sinteticas e 18 publicadas)
  ganho liquido        o aprendiz REPRESENTATIVO menos o melhor competidor offline do MESMO espaco de acoes: lab, Thompson com estrutura (Entrada 295) menos o cronograma validado; DE estrategias, Q-Learning com desempate aleatorio ajustado por funcao
                       menos o cronograma validado; DE parametros, SHADE menos a distribuicao estatica validada; escalonamento, Q-Learning com desempate aleatorio menos a acao validada. Alternativa: lab, o melhor aprendiz generico; DE estrategias,
                       o melhor dos 14; DE parametros, JADE; escalonamento, o Q-Learning padrao
  margens              lab 0,5 ponto de n; DE 0,1 decada; escalonamento 0,05 ponto percentual (para normalizar entre hospedeiros)
Unidade: a celula (funcao BBOB, celula do laboratorio, classe de instancias). O potencial de DE e escalonamento e' um LIMITE INFERIOR proxy do potencial verdadeiro (oraculo estatico por instancia e cronograma de uma troca).
Escreve results/entrada296_cells.csv, entrada296_summary.csv, entrada296_report.txt e entrada296_predictions.csv. Uso: python -m analysis.report_entrada296_potential_audit
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results"
MARGIN = {"lab": 0.5, "de_strategy": 0.1, "de_pc": 0.1, "sched": 0.05}
PRACTICAL = ["de_strategy", "de_pc", "sched"]
LEARNERS14 = ["ql_rt", "ucb", "pg", "pm", "ap", "ql_rt_rel", "ucb_rel", "pg_rel", "pm_rel", "ap_rel", "grg_success", "grg_rel", "swucb_success", "swucb_rel"]


def het_potential(df, key_col, keys):
    """P_het por funcao a partir de dados de ajuste (colunas fun, inst, seed_i, <key_col>, lg): validacao cruzada nas sementes dos dois lados."""
    out = {}
    for f, d in df.groupby("fun"):
        piv = d.pivot_table(index=["inst", "seed_i"], columns=key_col, values="lg")[keys]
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
    return pd.Series(out)


def dyn_headroom(single_best, ladder, funs):
    """P_dyn = media do melhor estatico menos a do melhor dos cronogramas (candidatos cujo nome comeca por ["sched")."""
    sched = pd.Series({f: ladder[(ladder.fun == f) & ladder.spec.str.startswith('["sched"')].groupby("spec").lg.mean().min() for f in funs})
    return (single_best.reindex(funs) - sched.reindex(funs))


def cells_lab():
    p = R / "entrada295_table.csv"
    if not p.exists():
        return []
    T = pd.read_csv(p)
    rows = []
    for c, d in T[T.learner == "thompson_ideal"].groupby("cell"):
        r = d.iloc[0]
        rows.append(dict(host="lab", cell=c, phi=float(r.informed_exact - r.sched_val), net=float(r.diff_vs_sched), net_alt=float(r.best_generic_mean - r.sched_val)))
    return rows


def cells_de_strategy():
    G = pd.read_csv(R / "entrada293_gains.csv", index_col=0)
    tune = pd.read_csv(R / "de_tune_entrada289.csv")
    lad = pd.read_csv(R / "de_ladder_tune_entrada293.csv")
    funs = list(G.index)
    ph = het_potential(tune, "method", [f"arm{a}" for a in range(5)]).reindex(funs)
    phi = ph.clip(lower=0)                     # o competidor e' o CRONOGRAMA, que ja' captura a folga dinamica: so' a heterogeneidade por instancia e' potencial alem dele
    best14 = G[LEARNERS14].max(axis=1)
    return [dict(host="de_strategy", cell=f"f{f}", phi=float(phi[f]), net=float(G.ql_rt[f] - G.sched_val[f]), net_alt=float(best14[f] - G.sched_val[f])) for f in funs]


def cells_de_pc():
    G = pd.read_csv(R / "entrada294c_gains.csv", index_col=0)
    pot = pd.read_csv(R / "entrada294b_potential.csv", index_col=0)
    return [dict(host="de_pc", cell=f"f{f}", phi=float(pot.Phi[f]), net=float(G.shade[f] - G.val_dist[f]), net_alt=float(G.jade[f] - G.val_dist[f])) for f in G.index]


def cells_sched():
    cf = pd.read_csv(R / "entrada283_cf_vs_val.csv")
    c3 = pd.read_csv(R / "entrada283_cells.csv").set_index("cell")
    rows = []
    for _, r in cf[cf.conjunto == "sintetico"].iterrows():
        key = f"{r.espaco}|{r.cell}"
        if key in c3.index:
            c = c3.loc[key]
            rows.append(dict(host="sched", cell=key, phi=float(max(0.0, r.h_cf - r.g_val)), net=float(c.g_rt - c.g_val), net_alt=float(c.g_ql - c.g_val)))
    pub = pd.read_csv(R / "entrada283_cells.csv")
    pub = pub[(pub.coll == "publicado") & pub.folga.notna()]
    for _, c in pub.iterrows():
        rows.append(dict(host="sched", cell=c.cell, phi=float(max(0.0, c.folga - c.g_val)), net=float(c.g_rt - c.g_val), net_alt=float(c.g_ql - c.g_val)))
    return rows


def summarize(cells):
    """Resumo por hospedeiro. Celula SEM potencial = potencial abaixo de uma margem; COM potencial = pelo menos uma margem."""
    cells = cells.copy()
    cells["m"] = cells.host.map(MARGIN)
    cells["phi_n"], cells["net_n"] = cells.phi / cells.m, cells.net / cells.m
    cells["free"] = cells.phi < cells.m
    rows = []
    for h, d in cells.groupby("host", sort=False):
        fr, po = d[d.free], d[~d.free]
        rows.append(dict(host=h, n_cells=len(d), margin=MARGIN[h], phi_median=float(d.phi.median()), phi_mean=float(d.phi.mean()),
                         net_mean=float(d.net.mean()), net_median=float(d.net.median()), net_beyond=int((d.net > d.m).sum()), net_below=int((d.net < -d.m).sum()),
                         cells_without_potential=len(fr), without_potential_net_beyond=int((fr.net > fr.m).sum()),
                         cells_with_potential=len(po), with_potential_net_beyond=int((po.net > po.m).sum()),
                         with_potential_net_mean=float(po.net.mean()) if len(po) else float("nan"), net_alt_mean=float(d.net_alt.mean())))
    return cells, pd.DataFrame(rows)


def main():
    rows = cells_lab() + cells_de_strategy() + cells_de_pc() + cells_sched()
    cells, S = summarize(pd.DataFrame(rows))
    cells.to_csv(R / "entrada296_cells.csv", index=False)
    S.to_csv(R / "entrada296_summary.csv", index=False)
    lines = ["PRATICOS = DE estrategias (24 funcoes), DE parametros (24), escalonamento P||Cmax (42 celulas com folga); lab = celulas com qualidade oculta (Entrada 295). Ganho liquido = aprendiz representativo menos o melhor competidor offline do mesmo espaco de acoes.",
             S.round(3).to_string(index=False)]
    prac = cells[cells.host.isin(PRACTICAL)]
    fr, po = prac[prac.free], prac[~prac.free]
    lines.append(f"\ntres hospedeiros praticos ({len(prac)} celulas): sem potencial (abaixo de uma margem) {len(fr)} celulas, com o aprendiz representativo alem da margem em {int((fr.net > fr.m).sum())} ({100 * (fr.net > fr.m).mean():.1f}%); "
                 f"com potencial (pelo menos uma margem) {len(po)} celulas, alem da margem em {int((po.net > po.m).sum())} ({100 * (po.net > po.m).mean():.1f}%)")
    pc = cells[cells.host == "de_pc"]
    if len(pc) > 5 and pc.phi.nunique() > 1:
        rho = float(stats.spearmanr(pc.phi, pc.net).statistic)
        lines.append(f"controle de parametros (24 funcoes): Spearman(potencial, ganho liquido do SHADE sobre a distribuicao estatica) = {rho:+.3f}")
    lines.append("\nREANALISE DESCRITIVA, sem previsoes registradas (as correlacoes entre hospedeiros seriam artefato: termos compartilhados e confundimento por hospedeiro). O potencial de DE e escalonamento e' um limite inferior proxy; "
                 "nao inclui o erro de validacao do competidor offline nem a diversidade de parametros.")
    (R / "entrada296_report.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
