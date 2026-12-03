"""
analysis/report_entrada297_de_probe.py (Entrada 297, Ciclo 61, Fase 3)
======================================================================
Analise REGISTRADA da sonda e compromisso no DE/BBOB com o rotulo da funcao oculto (pmsp/de_probe.py; dados de experiment/run_cycle61_de_probe_entrada297.py). Unidade de analise: a FUNCAO (24).
Configuracao escolhida SO' nos dados de ajuste (validacao cruzada leave-one-instance-out nas instancias 1-5, sonda `mix`): o comprimento K da sonda e o encolhimento da LDA que maximizam o ganho medio do aprendiz de Bayes sobre o
compromisso agrupado. Depois o modelo de classe e a tabela G[c, B] sao ajustados em todo o ajuste e aplicados as execucoes de teste (instancias 6-15, 3 sementes), por consulta (as continuacoes bifurcadas ja' estao rodadas).
Aprendizes da familia: bayes (decisao de Bayes sobre a posteriori da classe; primario), map (a melhor continuacao da classe mais provavel), direct (ridge: preve os cinco log-erros finais das caracteristicas, sem classe), knn.
Degraus da familia (mesma sonda, mesmos estados): rnd (continuacao uniforme), pooled (a melhor continuacao media sobre as 24 funcoes: sem rotulo), label (a melhor continuacao de cada funcao no ajuste: com rotulo = o POTENCIAL),
best (a melhor continuacao a posteriori em cada execucao: limite otimista).
Comparacoes externas, nas mesmas instancias de teste (Entradas 289 e 293): controle aleatorio por geracao, estrategia agrupada (arm0), estrategia validada por funcao, cronograma validado e os quatorze aprendizes ajustados.
Estimandos (decadas de log10 do erro final; ganho = controle aleatorio por geracao menos o log-erro do metodo): potencial = pooled - label; ganho liquido = pooled - aprendiz; eficiencia = ganho liquido / potencial (razao das medias sobre as funcoes).
Leave-one-function-out (LOFO): o modelo e' reajustado sem a funcao avaliada (23 classes); a continuacao agrupada tambem e' recalculada sem ela.
Escreve results/entrada297_{gains,cv,runs}.csv, entrada297_report.txt, entrada297_predictions.csv. Uso: python -m analysis.report_entrada297_de_probe
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from pmsp import de_probe as PR

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results"
KS = (50, 100, 200)
SHRINKS = (0.1, 0.3)
FUNS = list(range(1, 25))
MARGIN = 0.1
LG = [f"lg{B}" for B in range(5)]
FAM14 = ["ql_rt", "ucb", "pg", "pm", "ap", "ql_rt_rel", "ucb_rel", "pg_rel", "pm_rel", "ap_rel", "grg_success", "grg_rel", "swucb_success", "swucb_rel"]


def feats_of(probe):
    return PR.FEATS_MIX if probe == "mix" else PR.FEATS_FIX


def fit_family(tune, K, shrink, probe="mix", exclude=None):
    """Modelo de classe (LDA), tabela G[c, B], continuacao agrupada e continuacao do rotulo, ajustados nas linhas de ajuste (sonda e K dados), sem a funcao `exclude`."""
    d = tune[(tune.probe == probe) & (tune.K == K)]
    if exclude is not None:
        d = d[d.fun != exclude]
    fs = feats_of(probe)
    lda = PR.LDA(shrink).fit(d[fs].to_numpy(float), d.fun.to_numpy())
    cl = [int(c) for c in lda.cl]
    G = PR.class_table(d, cl)
    return dict(lda=lda, G=G, classes=cl, pool=int(G.mean(0).argmin()), label={c: int(G[i].argmin()) for i, c in enumerate(cl)}, feats=fs, d=d)


def decisions(fit, d):
    """Continuacao escolhida por cada regra para cada linha de `d`."""
    from sklearn.linear_model import Ridge
    from sklearn.neighbors import KNeighborsRegressor
    lda, fs = fit["lda"], fit["feats"]
    X = d[fs].to_numpy(float)
    P = lda.post(X)
    tr = fit["d"]
    Ztr, Zte = (tr[fs].to_numpy(float) - lda.mu) / lda.sd, (X - lda.mu) / lda.sd
    Y = tr[LG].to_numpy(float)
    return dict(bayes=PR.decide_bayes(P, fit["G"]), map=PR.decide_map(P, fit["G"]),
                direct=Ridge(alpha=3.0).fit(Ztr, Y).predict(Zte).argmin(1),
                knn=KNeighborsRegressor(n_neighbors=7, weights="distance").fit(Ztr, Y).predict(Zte).argmin(1)), P


def eval_runs(test, fit, K, probe="mix"):
    """Uma linha por execucao de teste: o log-erro final de cada aprendiz e de cada degrau da familia (consulta ao valor da continuacao escolhida)."""
    d = test[(test.probe == probe) & (test.K == K)].reset_index(drop=True)
    dec, P = decisions(fit, d)
    L = d[LG].to_numpy(float)
    ix = np.arange(len(d))
    out = pd.DataFrame(dict(fun=d.fun.astype(int), inst=d.inst.astype(int), seed_i=d.seed_i.astype(int)))
    out["acc"] = (np.array(fit["classes"])[P.argmax(1)] == d.fun.to_numpy()).astype(float)
    for k, B in dec.items():
        out[k] = L[ix, B]
    out["pooled"] = L[:, fit["pool"]]
    out["label"] = [L[i, fit["label"][f]] if f in fit["label"] else np.nan for i, f in enumerate(d.fun.astype(int))]
    out["rnd"] = L.mean(1)
    out["best"] = L.min(1)
    return out


def cv_select(tune, probe="mix"):
    """Validacao cruzada leave-one-instance-out nas instancias de ajuste: devolve a tabela e (K, encolhimento) que maximizam o ganho medio (pooled - bayes) sobre as funcoes."""
    rows = []
    for K in KS:
        for sh in SHRINKS:
            runs = []
            for hold in sorted(tune.inst.unique()):
                fit = fit_family(tune[tune.inst != hold], K, sh, probe)
                runs.append(eval_runs(tune[tune.inst == hold], fit, K, probe))
            o = pd.concat(runs).groupby("fun").mean(numeric_only=True)
            lab = float((o.pooled - o.label).mean())
            rows.append(dict(K=K, shrink=sh, acc=float(o.acc.mean()), net_bayes=float((o.pooled - o.bayes).mean()), net_direct=float((o.pooled - o.direct).mean()),
                             label_value=lab, eff_bayes=float((o.pooled - o.bayes).mean() / lab) if abs(lab) > 1e-9 else np.nan))
    t = pd.DataFrame(rows)
    best = t.sort_values(["net_bayes", "K", "shrink"], ascending=[False, True, False]).iloc[0]
    return t, int(best.K), float(best.shrink)


def lofo(tune, test, K, shrink, probe="mix"):
    """Medias por funcao quando o modelo nunca viu a funcao avaliada."""
    rows = []
    for f in FUNS:
        fit = fit_family(tune, K, shrink, probe, exclude=f)
        o = eval_runs(test[test.fun == f], fit, K, probe)
        rows.append(dict(fun=f, bayes=o.bayes.mean(), pooled=o.pooled.mean(), direct=o.direct.mean(), acc=o.acc.mean()))
    return pd.DataFrame(rows).set_index("fun")


def boot_ci(x, b=10000, seed=1, q=(5, 95)):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), (b, len(x)))].mean(1)
    return tuple(float(v) for v in np.percentile(m, q))


def external(test_funs):
    """Controle aleatorio por geracao e os degraus e aprendizes das Entradas 289 e 293, por funcao (log-erro medio de teste e ganho em decadas)."""
    b = pd.read_csv(R / "de_test_base_entrada289.csv")
    rand = b[b.method == "rand"].groupby("fun").lg.mean().reindex(test_funs)
    g = pd.read_csv(R / "entrada293_gains.csv", index_col=0).reindex(test_funs)
    return rand, g


def select_only():
    """Escolhe K e o encolhimento SO' nos dados de ajuste (validacao cruzada leave-one-instance-out) e grava a escolha: o estagio de teste roda so' esse K."""
    tune = pd.read_csv(R / "de_probe_tune_entrada297.csv")
    cv, K, sh = cv_select(tune, "mix")
    cv.to_csv(R / "entrada297_cv.csv", index=False)
    (R / "entrada297_selected.json").write_text(json.dumps(dict(K=K, shrink=sh)), encoding="utf-8")
    print(cv.round(3).to_string(index=False))
    print(f"selecionado no ajuste: K = {K}, encolhimento = {sh}")


def main():
    tune = pd.read_csv(R / "de_probe_tune_entrada297.csv")
    test = pd.read_csv(R / "de_probe_test_entrada297.csv")
    cv, K, sh = cv_select(tune, "mix")
    cv.to_csv(R / "entrada297_cv.csv", index=False)
    sel = R / "entrada297_selected.json"
    if sel.exists():
        j = json.loads(sel.read_text(encoding="utf-8"))
        assert int(j["K"]) == K and abs(float(j["shrink"]) - sh) < 1e-12, "a escolha do ajuste mudou depois de rodar o teste"
    assert (test.K == K).any(), "o teste nao tem linhas para o K escolhido"
    fit = fit_family(tune, K, sh, "mix")
    runs = eval_runs(test, fit, K, "mix")
    runs.to_csv(R / "entrada297_runs.csv", index=False)
    fm = runs.groupby("fun").mean(numeric_only=True).reindex(FUNS)
    rand, g293 = external(FUNS)
    gain = pd.DataFrame({k: rand - fm[k] for k in ["bayes", "map", "direct", "knn", "pooled", "label", "rnd", "best"]})
    for k in ["pooled_single", "validated_single", "mix_val", "sched_val"] + FAM14:
        gain[k] = g293[k]
    gain.index.name = "fun"
    gain.to_csv(R / "entrada297_gains.csv")
    net = fm.pooled - fm.bayes
    pot = fm.pooled - fm.label
    lab_t = pd.Series({c: float(fit["G"][i, fit["pool"]] - fit["G"][i].min()) for i, c in enumerate(fit["classes"])}).reindex(FUNS)
    eff = float(net.mean() / pot.mean()) if abs(pot.mean()) > 1e-9 else float("nan")
    cells = pd.DataFrame(dict(host="de_probe", cell=[f"f{f}" for f in FUNS], phi=lab_t.to_numpy(float), net=net.to_numpy(float), net_alt=(fm.pooled - fm.direct).to_numpy(float), m=MARGIN))
    cells["phi_n"], cells["net_n"], cells["free"] = cells.phi / MARGIN, cells.net / MARGIN, cells.phi < MARGIN
    cells.to_csv(R / "entrada297_cells.csv", index=False)                                      # same layout as results/entrada296_cells.csv (phi: potential measured on the tuning data)
    # fixed-strategy probe (no exploration), same K and shrinkage
    fitf = fit_family(tune, K, sh, "fixed")
    runf = eval_runs(test, fitf, K, "fixed")
    fmf = runf.groupby("fun").mean(numeric_only=True).reindex(FUNS)
    potf = fmf.pooled - fmf.label
    efff = float((fmf.pooled - fmf.bayes).mean() / potf.mean()) if abs(potf.mean()) > 1e-9 else float("nan")
    lo = lofo(tune, test, K, sh, "mix")
    net_lo = lo.pooled - lo.bayes
    L = []
    P = lambda s: L.append(s)
    P(f"Entrada 297: sonda e compromisso, configuracao escolhida no ajuste: K = {K}, encolhimento = {sh}")
    P(cv.round(3).to_string(index=False))
    P(f"Acuracia de classe no teste (media das funcoes): {fm.acc.mean():.3f}")
    P(f"Ganho sobre o controle aleatorio (decadas, media das 24 funcoes): " + ", ".join(f"{k} {gain[k].mean():+.3f}" for k in ["pooled_single", "validated_single", "sched_val", "rnd", "pooled", "bayes", "map", "direct", "knn", "label", "best"]))
    P(f"Potencial (pooled - label, teste): {pot.mean():+.3f}; ganho liquido do Bayes sobre o compromisso agrupado: {net.mean():+.3f} (IC90 {boot_ci(net)[0]:+.3f}..{boot_ci(net)[1]:+.3f}); eficiencia {eff:.3f}")
    effs = {k: float((fm.pooled - fm[k]).mean() / pot.mean()) for k in ("map", "direct", "knn")}              # (the column 'map' collides with DataFrame.map: index, do not use attributes)
    P(f"Eficiencia: bayes {eff:.3f}, map {effs['map']:.3f}, direct {effs['direct']:.3f}, knn {effs['knn']:.3f}; sonda fixa: {efff:.3f}")
    P(f"LOFO: ganho liquido {net_lo.mean():+.3f} (dentro da familia {net.mean():+.3f}); acuracia {lo.acc.mean():.3f}")
    preds = []

    def add(pid, text, belief, value, ok):
        preds.append(dict(id=pid, text=text, belief=belief, value=value, ok=bool(ok)))

    best14 = max(gain[k].mean() for k in FAM14)
    eff_dir = float((fm.pooled - fm.direct).mean() / pot.mean()) if abs(pot.mean()) > 1e-9 else float("nan")
    rho = float(stats.spearmanr(lab_t.to_numpy(float), net.to_numpy(float)).statistic)
    nop = lab_t < MARGIN
    share = float((net[nop].abs() < MARGIN).mean()) if nop.any() else float("nan")
    add("C1", "acuracia de classe no teste >= 0,60", PRED["C1"], fm.acc.mean(), fm.acc.mean() >= 0.60)
    add("C2", "ganho liquido do Bayes sobre o compromisso agrupado >= 0,10 decada e p < 0,05 (postos sinalizados)", PRED["C2"], net.mean(), net.mean() >= MARGIN and stats.wilcoxon(net).pvalue < 0.05)
    add("C3", "eficiencia do Bayes >= 0,60", PRED["C3"], eff, eff >= 0.60)
    add("C4", "o ganho do Bayes sobre o controle aleatorio supera o da estrategia agrupada unica sem sonda (arm0)", PRED["C4"], gain.bayes.mean() - gain.pooled_single.mean(), gain.bayes.mean() > gain.pooled_single.mean())
    add("C5", "o Bayes passa o melhor dos 14 aprendizes genericos por >= 0,5 decada", PRED["C5"], gain.bayes.mean() - best14, gain.bayes.mean() - best14 >= 0.5)
    add("C6", "o Bayes fica >= 0,2 decada abaixo do cronograma validado por funcao (rotulo conhecido)", PRED["C6"], gain.sched_val.mean() - gain.bayes.mean(), gain.sched_val.mean() - gain.bayes.mean() >= 0.2)
    add("C7", "Spearman(potencial do ajuste, ganho liquido no teste) >= 0,50", PRED["C7"], rho, rho >= 0.5)
    add("C8", "onde o potencial do ajuste e' < 0,1 decada, |ganho liquido| < 0,1 em >= 75% das funcoes", PRED["C8"], share, share >= 0.75)
    add("C9", "LOFO (funcao nunca vista): ganho liquido do Bayes sobre o compromisso agrupado < 0,1 decada", PRED["C9"], net_lo.mean(), net_lo.mean() < MARGIN)
    add("C10", "LOFO: o ganho liquido e' negativo (pior que o compromisso agrupado)", PRED["C10"], net_lo.mean(), net_lo.mean() < 0)
    add("C11", "a eficiencia do Bayes passa a do aprendiz sem classe (ridge direto) por >= 0,20", PRED["C11"], eff - eff_dir, eff - eff_dir >= 0.20)
    add("C12", "a sonda que explora (mix) tem eficiencia maior que a fixa por >= 0,10", PRED["C12"], eff - efff, eff - efff >= 0.10)
    add("C13", "o potencial do rotulo no teste (pooled - label) e' >= 0,25 decada", PRED["C13"], pot.mean(), pot.mean() >= 0.25)
    add("C14", "custo da sonda: o ganho do compromisso agrupado fica a no maximo 0,3 decada do da estrategia agrupada unica sem sonda", PRED["C14"], gain.pooled_single.mean() - gain.pooled.mean(), gain.pooled_single.mean() - gain.pooled.mean() <= 0.3)
    pr = pd.DataFrame(preds)
    pr.to_csv(R / "entrada297_predictions.csv", index=False)
    P("Previsoes: " + ", ".join(f"{r.id} {'OK' if r.ok else 'FALHA'} ({r.value:+.3f})" for r in pr.itertuples()))
    P(f"Total: {int(pr.ok.sum())} de {len(pr)} (esperadas {pr.belief.sum():.1f})")
    P(f"Potencial e ganho liquido por funcao (decadas):\n" + pd.DataFrame(dict(pot_ajuste=lab_t, pot_teste=pot, liquido=net, liquido_lofo=net_lo)).round(2).to_string())
    (R / "entrada297_report.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


PRED = {"C1": 0.90, "C2": 0.85, "C3": 0.80, "C4": 0.75, "C5": 0.85, "C6": 0.65, "C7": 0.75, "C8": 0.75, "C9": 0.85, "C10": 0.70, "C11": 0.85, "C12": 0.50, "C13": 0.85, "C14": 0.75}   # beliefs registered before the battery (expected hits: sum)

if __name__ == "__main__":
    import sys
    select_only() if "--select" in sys.argv else main()
