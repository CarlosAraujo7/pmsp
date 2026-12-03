"""
analysis/make_fig_cec_v10_probe.py (Entrada 297)
================================================
Figura da Fase 3 do rascunho v10 (cec/fig_cec_probe.pdf; gitignored como as outras fig_cec*.pdf): sonda e compromisso no DE/BBOB com o rotulo da funcao oculto.
(a) a escada em decadas de ganho sobre o controle aleatorio por geracao (media das 24 funcoes): a estrategia agrupada unica (sem rotulo), o compromisso agrupado (mesma sonda), o aprendiz de Bayes, o compromisso com o rotulo,
    o cronograma validado por funcao (rotulo conhecido) e os 14 aprendizes genericos (o melhor deles).
(b) ganho liquido do Bayes sobre o compromisso agrupado contra o potencial do rotulo, por funcao (teste): dentro da familia (pontos pretos) e quando a funcao nunca foi vista (LOFO, vermelho); a diagonal e' a eficiencia 1.
(c) eficiencia por aprendiz e por tipo de sonda: Bayes, MAP, kNN, ridge direto (sem classe) e Bayes com a sonda fixa (sem exploracao).
Fontes: results/entrada297_gains.csv, entrada297_runs.csv, entrada297_report.txt, entrada297_selected.json, de_probe_tune/test_entrada297.csv. Uso: python -m analysis.make_fig_cec_v10_probe
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis import report_entrada297_de_probe as AN

ROOT = Path(__file__).resolve().parent.parent
plt.rcParams.update({"font.size": 6.5, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5, "font.family": "serif"})
GREEN, ORANGE, BLUE, RED = "#1b9e77", "#d95f02", "#1f77b4", "#d7301f"


def compute(R: Path):
    """Recalcula do ajuste e do teste (mesmas funcoes do relatorio) tudo o que a figura precisa."""
    tune = pd.read_csv(R / "de_probe_tune_entrada297.csv")
    test = pd.read_csv(R / "de_probe_test_entrada297.csv")
    sel = json.loads((R / "entrada297_selected.json").read_text(encoding="utf-8"))
    K, sh = int(sel["K"]), float(sel["shrink"])
    fit = AN.fit_family(tune, K, sh, "mix")
    runs = AN.eval_runs(test, fit, K, "mix")
    fm = runs.groupby("fun").mean(numeric_only=True).reindex(AN.FUNS)
    fitf = AN.fit_family(tune, K, sh, "fixed")
    fmf = AN.eval_runs(test, fitf, K, "fixed").groupby("fun").mean(numeric_only=True).reindex(AN.FUNS)
    lo = AN.lofo(tune, test, K, sh, "mix")
    pot = fm.pooled - fm.label
    eff = {k: float((fm.pooled - fm[k]).mean() / pot.mean()) for k in ("bayes", "map", "knn", "direct")}
    eff["fixed"] = float((fmf.pooled - fmf.bayes).mean() / (fmf.pooled - fmf.label).mean())
    return dict(fm=fm, net=fm.pooled - fm.bayes, pot=pot, net_lo=lo.pooled - lo.bayes, eff=eff, K=K, sh=sh)


def make(R: Path, out: Path, preview: Path | None = None):
    d = compute(R)
    G = pd.read_csv(R / "entrada297_gains.csv", index_col=0)
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.16, 2.4), gridspec_kw={"width_ratios": [1.25, 1.0, 1.0], "wspace": 0.55})
    # (a) ladder of mean gains
    best14 = max(AN.FAM14, key=lambda k: G[k].mean())
    items = [("validated schedule (label known)", G.sched_val.mean(), BLUE), ("label commit (same probe)", G.label.mean(), BLUE), ("Bayes learner (hidden label)", G.bayes.mean(), GREEN),
             ("pooled commit (same probe)", G.pooled.mean(), BLUE), ("pooled single strategy", G.pooled_single.mean(), BLUE), ("best of 14 generic learners", G[best14].mean(), ORANGE)]
    ys = np.arange(len(items))[::-1]
    for y, (lab, v, col) in zip(ys, items):
        a.plot([v], [y], "o", color=col, ms=3.2)
        a.plot([0, v], [y, y], "-", color=col, lw=0.6, alpha=0.5)
    a.axvline(0, color="0.4", lw=0.5)
    a.set_yticks(ys)
    a.set_yticklabels([i[0] for i in items], fontsize=5.6)
    a.set_xlabel("mean gain over random choice (decades)")
    a.set_title(f"(a) 24 BBOB functions, probe $K={d['K']}$", loc="left", fontsize=6.4)
    # (b) net gain against potential
    lim = max(float(d["pot"].max()), float(d["net"].max()), 0.5) * 1.15
    a_ = np.linspace(-0.3, lim, 50)
    b.plot(a_, a_, "-", color="0.6", lw=0.6)
    b.axhline(0, color="0.4", lw=0.5)
    b.plot(d["pot"], d["net"], "o", color="black", ms=2.6, label="known function")
    b.plot(d["pot"], d["net_lo"], "s", color=RED, ms=2.4, label="unseen function (LOFO)")
    b.set_xscale("symlog", linthresh=0.1)
    b.set_yscale("symlog", linthresh=0.1)
    b.set_xlabel("potential of the label (decades)")
    b.set_ylabel("net gain over the pooled commit")
    b.legend(fontsize=4.8, frameon=False, loc="upper left", handlelength=0.8, labelspacing=0.2, borderaxespad=0.1)
    b.set_title("(b) per function; diagonal: efficiency 1", loc="left", fontsize=6.4)
    # (c) efficiency by learner
    e8 = {}
    if (R / "entrada298_gains.csv").exists():                                                  # replication on the fresh instances 16-25 (Entry 298), when the file exists
        G8 = pd.read_csv(R / "entrada298_gains.csv", index_col=0)
        ef = lambda p, x, l: float((G8[x].mean() - G8[p].mean()) / (G8[l].mean() - G8[p].mean()))
        e8 = {"bayes": ef("pooled_mix", "bayes_mix", "label_mix"), "direct": ef("pooled_mix", "direct_mix", "label_mix"), "fixed": ef("pooled_fixed", "bayes_fixed", "label_fixed")}
    names = [("Bayes,\nrandom probe", "bayes", GREEN), ("ridge,\nno class", "direct", ORANGE), ("Bayes,\npooled probe", "fixed", GREEN)]
    for i, (lab, k, col) in enumerate(names):
        c.bar(i - 0.19, d["eff"][k], 0.34, color=col, lw=0)
        c.text(i - 0.19, d["eff"][k] + 0.03, f"{d['eff'][k]:.2f}", ha="center", fontsize=4.8)
        if k in e8:
            c.bar(i + 0.19, e8[k], 0.34, color=col, alpha=0.4, lw=0)
            c.text(i + 0.19, e8[k] + 0.03, f"{e8[k]:.2f}", ha="center", fontsize=4.8)
    c.axhline(0, color="0.4", lw=0.5)
    c.axhline(1, color="0.6", lw=0.5, ls=":")
    c.set_ylim(0, 1.3)
    c.set_xticks(range(len(names)))
    c.set_xticklabels([n[0] for n in names], fontsize=5.0)
    c.set_ylabel("efficiency")
    if e8:
        from matplotlib.patches import Patch
        c.legend(handles=[Patch(color="0.35", label="instances 6-15"), Patch(color="0.35", alpha=0.4, label="fresh 16-25")], fontsize=4.6, frameon=False, loc="upper center", ncol=2, handlelength=0.9, borderaxespad=0.1)
    c.set_title("(c) share of the potential realised", loc="left", fontsize=6.4)
    fig.savefig(out, bbox_inches="tight")
    if preview is not None:
        fig.savefig(preview, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return d


if __name__ == "__main__":
    R = ROOT / "results"
    make(R, ROOT / "cec" / "fig_cec_probe.pdf", R / "_scratch_probe" / "fig_cec_probe_preview.png")
    print("cec/fig_cec_probe.pdf written")
