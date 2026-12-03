"""
analysis/report_entrada298_fresh.py (Entrada 298, Ciclo 61b)
============================================================
Analise REGISTRADA da confirmacao da sonda e compromisso em instancias novas (16-25) do BBOB. Os modelos de classe sao os da Entrada 297 (ajustados nas instancias 1-5, sem reajuste): a sonda `mix` em K = 200 e a
sonda `fixed` (so' arm0) no K escolhido para ela so' no ajuste (results/entrada298_selected.json). Unidade de analise: a FUNCAO (24); ganho = controle aleatorio por geracao menos o log-erro, em decadas, tudo medido nas
MESMAS instancias novas (controles rodados na bateria): estrategia agrupada unica = arm0 (escolhida a priori na Entrada 297), estrategia validada por funcao = a melhor das cinco no ajuste da Entrada 289 (instancias 1-5).
Estimandos como na Entrada 297: potencial = compromisso agrupado - compromisso com o rotulo (mesma sonda); ganho liquido = compromisso agrupado - aprendiz; eficiencia = razao das medias.
Escreve results/entrada298_{gains,cells,predictions}.csv e entrada298_report.txt. Uso: python -m analysis.report_entrada298_fresh
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from analysis import report_entrada297_de_probe as AN

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results"
FUNS = AN.FUNS
MARGIN = AN.MARGIN
PRED = {"D1": 0.85, "D2": 0.80, "D3": 0.85, "D4": 0.80, "D5": 0.70, "D6": 0.80, "D7": 0.70, "D8": 0.80, "D9": 0.75, "D10": 0.75}   # beliefs registered before the battery (expected hits: 7.8)


def wil(x):
    x = np.asarray(x, float)
    return float(stats.wilcoxon(x).pvalue) if (x != 0).any() else 1.0


def build(R: Path):
    """Calcula tudo a partir dos arquivos registrados (a unidade e' a funcao); devolve (texto, previsoes, ganhos, celulas)."""
    tune = pd.read_csv(R / "de_probe_tune_entrada297.csv")
    fresh = pd.read_csv(R / "de_probe_fresh_entrada298.csv")
    ctrl = pd.read_csv(R / "de_controls_fresh_entrada298.csv")
    sel = json.loads((R / "entrada298_selected.json").read_text(encoding="utf-8"))
    Km, shm, Kf, shf = int(sel["mix"]["K"]), float(sel["mix"]["shrink"]), int(sel["fixed"]["K"]), float(sel["fixed"]["shrink"])
    fit_m, fit_f = AN.fit_family(tune, Km, shm, "mix"), AN.fit_family(tune, Kf, shf, "fixed")
    fm = {"mix": AN.eval_runs(fresh, fit_m, Km, "mix").groupby("fun").mean(numeric_only=True).reindex(FUNS),
          "fixed": AN.eval_runs(fresh, fit_f, Kf, "fixed").groupby("fun").mean(numeric_only=True).reindex(FUNS)}
    c = ctrl.groupby(["fun", "method"]).lg.mean().unstack().reindex(FUNS)
    rand = c["rand"]
    t289 = pd.read_csv(R / "de_tune_entrada289.csv")
    arms = t289[t289.method.str.startswith("arm")].groupby(["fun", "method"]).lg.mean().unstack().reindex(FUNS)
    val_arm = arms.idxmin(axis=1)
    gain = pd.DataFrame(index=pd.Index(FUNS, name="fun"))
    gain["pooled_single"] = rand - c["arm0"]
    gain["validated_strategy"] = pd.Series({f: rand[f] - c.loc[f, val_arm[f]] for f in FUNS})
    for fam, f_ in fm.items():
        for k in ("bayes", "pooled", "label", "best", "direct"):
            gain[f"{k}_{fam}"] = rand - f_[k]
    net = {fam: f_.pooled - f_.bayes for fam, f_ in fm.items()}
    pot = {fam: f_.pooled - f_.label for fam, f_ in fm.items()}
    eff = {fam: float(net[fam].mean() / pot[fam].mean()) if abs(pot[fam].mean()) > 1e-9 else float("nan") for fam in fm}
    phi = {}
    for fam, fit in (("mix", fit_m), ("fixed", fit_f)):
        phi[fam] = pd.Series({cl: float(fit["G"][i, fit["pool"]] - fit["G"][i].min()) for i, cl in enumerate(fit["classes"])}).reindex(FUNS)
    cells = pd.concat([pd.DataFrame(dict(host=f"de_probe_{fam}", cell=[f"f{f}" for f in FUNS], phi=phi[fam].to_numpy(float), net=net[fam].to_numpy(float), net_alt=(fm[fam].pooled - fm[fam].direct).to_numpy(float), m=MARGIN)) for fam in fm])
    L = [f"Entrada 298: confirmacao em instancias novas 16-25; sonda mix K = {Km} (encolhimento {shm}), sonda fixed K = {Kf} (encolhimento {shf})",
         f"acuracia de classe: mix {fm['mix'].acc.mean():.3f}, fixed {fm['fixed'].acc.mean():.3f}",
         "ganho medio sobre o controle aleatorio (decadas): " + ", ".join(f"{k} {gain[k].mean():+.3f}" for k in gain.columns),
         f"potencial (compromisso agrupado - com rotulo): mix {pot['mix'].mean():+.3f}, fixed {pot['fixed'].mean():+.3f}; ganho liquido do Bayes: mix {net['mix'].mean():+.3f}, fixed {net['fixed'].mean():+.3f}; eficiencia: mix {eff['mix']:.3f}, fixed {eff['fixed']:.3f}"]
    d5 = gain["bayes_fixed"] - gain["pooled_single"]
    d5m = gain["bayes_mix"] - gain["pooled_single"]
    L.append(f"Bayes de sonda fixa menos estrategia agrupada unica: {d5.mean():+.3f} (a frente por >= 0,1 em {int((d5 >= 0.1).sum())}, atras em {int((d5 <= -0.1).sum())}); sonda que explora: {d5m.mean():+.3f} (a frente {int((d5m >= 0.1).sum())}, atras {int((d5m <= -0.1).sum())}); "
             f"Bayes de sonda fixa menos estrategia validada por funcao: {(gain['bayes_fixed'] - gain['validated_strategy']).mean():+.3f}")
    share = float(pot["fixed"].loc[[8, 9, 12]].sum() / pot["fixed"].sum()) if pot["fixed"].sum() > 0 else float("nan")
    L.append(f"potencial de sonda fixa carregado por f8, f9 e f12: {100 * share:.1f}%; sem elas o potencial medio e' {pot['fixed'].drop([8, 9, 12]).mean():+.3f}")
    preds = []

    def add(pid, text, value, ok):
        preds.append(dict(id=pid, text=text, belief=PRED[pid], value=float(value), ok=bool(ok)))

    add("D1", "sonda que explora: ganho liquido sobre o compromisso agrupado >= 0,10 decada e p < 0,05 (postos sinalizados)", net["mix"].mean(), net["mix"].mean() >= MARGIN and wil(net["mix"]) < 0.05)
    add("D2", "sonda que explora: eficiencia >= 0,60", eff["mix"], eff["mix"] >= 0.60)
    add("D3", "sonda fixa: ganho liquido sobre o compromisso agrupado >= 0,10 decada e p < 0,05", net["fixed"].mean(), net["fixed"].mean() >= MARGIN and wil(net["fixed"]) < 0.05)
    add("D4", "sonda fixa: eficiencia >= 0,60", eff["fixed"], eff["fixed"] >= 0.60)
    add("D5", "sonda fixa: o Bayes passa a estrategia agrupada unica (arm0, sem sonda) por >= 0,30 decada, p < 0,05 (unidade: a funcao)", d5.mean(), d5.mean() >= 0.30 and wil(d5) < 0.05)
    add("D6", "o ganho do Bayes de sonda fixa passa o da sonda que explora por >= 0,20 decada", gain["bayes_fixed"].mean() - gain["bayes_mix"].mean(), gain["bayes_fixed"].mean() - gain["bayes_mix"].mean() >= 0.20)
    add("D7", "o Bayes de sonda fixa fica no maximo 0,20 decada abaixo da estrategia validada por funcao (que conhece o rotulo)", gain["bayes_fixed"].mean() - gain["validated_strategy"].mean(), gain["bayes_fixed"].mean() >= gain["validated_strategy"].mean() - 0.20)
    add("D8", "acuracia de classe da sonda fixa >= 0,70", fm["fixed"].acc.mean(), fm["fixed"].acc.mean() >= 0.70)
    add("D9", "f8, f9 e f12 carregam pelo menos 70% do potencial medio da sonda fixa", share, share >= 0.70)
    add("D10", "a sonda que explora passa a estrategia agrupada unica por menos de 0,30 decada", d5m.mean(), d5m.mean() < 0.30)
    pr = pd.DataFrame(preds)
    L.append("Previsoes: " + ", ".join(f"{r.id} {'OK' if r.ok else 'FALHA'} ({r.value:+.3f})" for r in pr.itertuples()))
    L.append(f"Total: {int(pr.ok.sum())} de {len(pr)} (esperadas {pr.belief.sum():.1f})")
    L.append("Ganho por funcao (decadas):\n" + gain[["pooled_single", "validated_strategy", "pooled_fixed", "bayes_fixed", "label_fixed", "pooled_mix", "bayes_mix", "label_mix"]].round(2).to_string())
    return "\n".join(L), pr, gain, cells


def main():
    text, pr, gain, cells = build(R)
    pr.to_csv(R / "entrada298_predictions.csv", index=False)
    gain.to_csv(R / "entrada298_gains.csv")
    cells.to_csv(R / "entrada298_cells.csv", index=False)
    (R / "entrada298_report.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
