"""
analysis/report_entrada295_lo_bayes.py (Entrada 295, Ciclo 60)
==============================================================
Relatorio da bateria do APRENDIZ COM ESTRUTURA no laboratorio com qualidade oculta (experiment/run_cycle60_lo_bayes_entrada295.py; pmsp/lo_bayes.py). Diferencas PAREADAS (mesma semente de teste, mesmo q e mesmo nivel inicial
por repeticao) contra o cronograma validado e contra os aprendizes genericos gravados nas Entradas 292, 292b, 292c e 295 (celulas novas X10 e X60). Valores exatos do aleatorio e do oraculo informado dos CSVs exatos.
  captura        (nivel - aleatorio exato) / (oraculo informado exato - aleatorio exato)
  eficiencia     (nivel - cronograma validado) / (oraculo informado exato - cronograma validado): a fracao do POTENCIAL de aprendizado alem do melhor competidor offline que o aprendiz realiza (negativa = pior que o cronograma)
  alem da margem a diferenca pareada tem limite inferior do IC90 (1,645 EP) acima da margem de 0,5 ponto
Escreve results/entrada295_report.txt, entrada295_table.csv e entrada295_predictions.csv. Uso: python -m analysis.report_entrada295_lo_bayes
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results"
CELLS = ["X10", "X25", "X40", "X60", "XN200", "X400", "X800", "X1600"]
NEW = ("X10", "X60")
MARGIN = 0.5
Z90 = 1.645
NONGENERIC = {"rand", "fixed0", "fixed1", "mix_val", "sched_val", "oracle_inf", "oracle_class"}


def exact(name):
    if name in ("X25", "X40"):
        f = "entrada292_lo_exact.csv"
    elif name in ("XN200", "X400", "X800"):
        f = "entrada292b_lo_exact.csv"
    elif name == "X1600":
        f = "entrada292c_lo_exact.csv"
    else:
        f = "entrada295_lo_exact.csv"
    d = pd.read_csv(R / f).set_index("cell").loc[name]
    return float(d["rand"]), float(d["dyn_informed"]), int(d["n"]), int(d["T"])      # d.T seria a transposta da Series, nao a coluna T


def stored(name):
    p = R / (f"entrada295_lo_runs_{name}.npz" if name in NEW else f"entrada292_lo_runs_{name}.npz")
    return dict(np.load(p))


def paired(a, b):
    d = np.asarray(a, np.float64) - np.asarray(b, np.float64)
    return float(d.mean()), Z90 * float(d.std(ddof=1) / np.sqrt(len(d)))


def beyond(a, b):
    m, hw = paired(a, b)
    return (m - hw) > MARGIN


def main():
    S = {c: stored(c) for c in CELLS}
    B = {c: dict(np.load(R / f"entrada295_lo_bayes_runs_{c}.npz")) for c in CELLS}
    EX = {c: exact(c) for c in CELLS}
    pair = json.loads((R / "entrada295_pairing_check.json").read_text(encoding="utf-8"))
    rows = []
    for c in CELLS:
        rnd, inf, n, T = EX[c]
        s = S[c]
        sched_mean = float(s["sched_val"].mean())
        gen = {k: float(v.mean()) for k, v in s.items() if k not in NONGENERIC}
        best_gen_k = max(gen, key=gen.get)
        for key, arr in B[c].items():
            m, hw = paired(arr, s["sched_val"])
            rows.append(dict(cell=c, n=n, T=T, learner=key, mean=float(arr.mean()), se=float(np.std(arr, ddof=1) / np.sqrt(len(arr))), rand_exact=rnd, informed_exact=inf, sched_val=sched_mean,
                             best_generic=best_gen_k, best_generic_mean=gen[best_gen_k], diff_vs_sched=m, hw90=hw, beyond_margin=int(beyond(arr, s["sched_val"])),
                             capture=(float(arr.mean()) - rnd) / (inf - rnd), efficiency=(float(arr.mean()) - sched_mean) / (inf - sched_mean) if inf > sched_mean + 1e-9 else float("nan"),
                             shortfall=inf - float(arr.mean()), capture_sched=(sched_mean - rnd) / (inf - rnd), capture_best_generic=(gen[best_gen_k] - rnd) / (inf - rnd)))
    T_ = pd.DataFrame(rows)
    T_.to_csv(R / "entrada295_table.csv", index=False)
    g = lambda c, k: T_[(T_.cell == c) & (T_.learner == k)].iloc[0]
    lines = ["pareamento com o hospedeiro congelado (RLS_1 fixo e oraculo informado, repeticao a repeticao): " + "; ".join(f"{c}: {all(v for kk, v in r.items() if kk.endswith('_equal'))}" for c, r in pair.items())]
    lines.append(f"{'celula':6s} {'n':>5s} {'aleat.':>7s} {'cronogr.':>8s} {'melhor gen.':>11s} {'Thompson':>9s} {'miope':>7s} {'oraculo':>8s} | {'Th-cron.':>9s} {'(+-IC90)':>9s} | cap.cron. cap.gen. cap.Th. efic.Th. falta")
    for c in CELLS:
        th, my = g(c, "thompson_ideal"), g(c, "myopic_ideal")
        lines.append(f"{c:6s} {int(th.n):5d} {th.rand_exact:7.2f} {th.sched_val:8.2f} {th.best_generic_mean:11.2f} {th['mean']:9.2f} {my['mean']:7.2f} {th.informed_exact:8.2f} | {th.diff_vs_sched:+9.2f} {th.hw90:9.2f} | "
                     f"{th.capture_sched:9.3f} {th.capture_best_generic:8.3f} {th.capture:7.3f} {th.efficiency:8.3f} {th.shortfall:5.2f}")
    lines.append("\nrobustez (previa mal especificada e grade fina, sem os valores verdadeiros no suporte):")
    for c in ("X40", "X400"):
        for k in ("thompson_ideal", "myopic_ideal", "thompson_misspec", "myopic_misspec", "thompson_fine", "myopic_fine"):
            r = g(c, k)
            lines.append(f"  {c:5s} {k:17s} media {r['mean']:7.2f} | menos o cronograma {r.diff_vs_sched:+6.2f} +- {r.hw90:.2f} | captura {r.capture:.3f}")
    P = []

    def add(pid, prob, text, ok, detail):
        P.append(dict(id=pid, prob=prob, text=text, ok=int(bool(ok)), detail=detail))

    d = lambda c, k: f"{g(c, k).diff_vs_sched:+.2f}+-{g(c, k).hw90:.2f}"
    add("B1", 0.90, "em X40 o Thompson (previa ideal) passa o cronograma validado alem da margem (limite inferior do IC90 pareado > 0,5)", bool(g("X40", "thompson_ideal").beyond_margin), d("X40", "thompson_ideal"))
    add("B2", 0.85, "em X40 o Bayes-miope (previa ideal) passa o cronograma validado alem da margem", bool(g("X40", "myopic_ideal").beyond_margin), d("X40", "myopic_ideal"))
    b3 = [bool(g(c, "thompson_ideal").beyond_margin) for c in ("XN200", "X400", "X800")]
    add("B3", 0.85, "em XN200, X400 e X800 o Thompson passa o cronograma validado alem da margem nas tres", all(b3), "; ".join(f"{c} {d(c, 'thompson_ideal')}" for c in ("XN200", "X400", "X800")))
    add("B4", 0.85, "em X1600 o Thompson passa o cronograma validado alem da margem", bool(g("X1600", "thompson_ideal").beyond_margin), d("X1600", "thompson_ideal"))
    add("B5", 0.75, "a captura da folga informada pelo Thompson em X800 e' pelo menos 0,85", g("X800", "thompson_ideal").capture >= 0.85, f"{g('X800', 'thompson_ideal').capture:.3f}")
    sf = [float(g(c, "thompson_ideal").shortfall) for c in ("X40", "XN200", "X400", "X800", "X1600")]
    add("B6", 0.65, "a falta do Thompson para o oraculo informado exato diminui monotonicamente com n (X40, XN200, X400, X800, X1600)", all(sf[i] > sf[i + 1] for i in range(4)), ", ".join(f"{x:.2f}" for x in sf))
    b7 = [bool(g(c, "thompson_fine").beyond_margin) for c in ("X40", "X400")]
    add("B7", 0.65, "com a grade fina (suporte desconhecido) o Thompson passa o cronograma alem da margem em X40 e em X400", all(b7), "; ".join(f"{c} {d(c, 'thompson_fine')}" for c in ("X40", "X400")))
    add("B8", 0.60, "com a previa mal especificada o Thompson passa o cronograma alem da margem em X40", bool(g("X40", "thompson_misspec").beyond_margin), d("X40", "thompson_misspec"))
    e10, e40 = g("X10", "thompson_ideal").efficiency, g("X40", "thompson_ideal").efficiency
    add("B9", 0.55, "a eficiencia do Thompson em X10 (c = 0,10) e' pelo menos 0,15 menor que em X40 (c = 0,40): a informacao limita o horizonte curto", (e40 - e10) >= 0.15, f"X10 {e10:.3f}, X40 {e40:.3f}")
    add("B10", 0.60, "em X10 o Thompson passa o cronograma validado alem da margem", bool(g("X10", "thompson_ideal").beyond_margin), d("X10", "thompson_ideal"))
    gen_ok = [(g(c, "thompson_ideal")["mean"] > g(c, "thompson_ideal").best_generic_mean) for c in CELLS if c != "X60"]
    add("B11", 0.85, "em cada uma das sete celulas com qualidade oculta e folga (todas menos X60) a media do Thompson supera a do melhor aprendiz generico gravado", all(gen_ok),
        "; ".join(f"{c} {g(c, 'thompson_ideal')['mean']:.2f} contra {g(c, 'thompson_ideal').best_generic} {g(c, 'thompson_ideal').best_generic_mean:.2f}" for c in CELLS if c != "X60"))
    dm, hw = paired(B["X800"]["thompson_ideal"], B["X800"]["myopic_ideal"])
    add("B12", 0.80, "em X800 o Thompson passa o Bayes-miope em pelo menos 0,3 ponto", dm >= 0.3, f"{dm:+.2f}+-{hw:.2f}")
    m60, hw60 = paired(B["X60"]["thompson_ideal"], S["X60"]["sched_val"])
    add("B13", 0.65, "em X60 (perto do teto; folga exata de 0,3 ponto) o Thompson fica dentro da margem do cronograma validado (IC90 dentro de +-0,5)", (m60 - hw60) > -MARGIN and (m60 + hw60) < MARGIN, f"{m60:+.2f}+-{hw60:.2f}")
    lines.append("\n===== PREVISOES =====")
    for p in P:
        lines.append(f"{p['id']:3s} ({int(round(100 * p['prob']))}%) {'OK  ' if p['ok'] else 'FALHOU'}  {p['text']}\n        {p['detail']}")
    lines.append(f"\nprevisoes confirmadas: {sum(p['ok'] for p in P)} de {len(P)}; probabilidade esperada: {sum(p['prob'] for p in P):.1f}")
    (R / "entrada295_report.txt").write_text("\n".join(lines), encoding="utf-8")
    pd.DataFrame(P).to_csv(R / "entrada295_predictions.csv", index=False)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
