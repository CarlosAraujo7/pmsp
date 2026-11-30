"""
analysis/report_entrada292b_lo.py (Entrada 292b)
================================================
Relatorio do seguimento do laboratorio LeadingOnes: serie de ESCALA (a captura dos aprendizes e do cronograma validado cresce com n? ha' cruzamento com qualidade oculta?) e serie de DESLOCAMENTO
(o conhecimento offline de H40 transferido a classes com q = 2 e q = 0,5). Mesma regra estrita e mesma margem da Entrada 292 (analysis/report_entrada292_lo.py). Escreve results/entrada292b_report.txt,
entrada292b_series.csv e entrada292b_predictions.csv. Uso: python -m analysis.report_entrada292b_lo
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from analysis.report_entrada292_lo import BASE, LEARNERS, M, R, Z, Lab  # noqa: E402

HET = ["X40", "XN200", "X400", "X800"]
HOM = ["H40", "N200", "H400", "H800"]
NS = {"X40": 100, "XN200": 200, "X400": 400, "X800": 800, "H40": 100, "N200": 200, "H400": 400, "H800": 800}
XL = [f"x_{f}_tuned" for f in ["grg", "ql_std", "ql_rt", "ucb", "pg", "pm", "ap", "etc", "swucb"]]


class Lab2(Lab):
    def __init__(self):
        e1 = pd.read_csv(R / "entrada292_lo_exact.csv").set_index("cell")
        e2 = pd.read_csv(R / "entrada292b_lo_exact.csv").set_index("cell")
        self.ex = pd.concat([e1, e2])
        self.S, self.cells, self.adj = {}, [], {}
        for c in self.ex.index:
            f = R / f"entrada292_lo_{c}_summary.csv"
            if not f.exists():
                continue
            df = pd.read_csv(f)
            arm = int(df.loc[df.method == "rand", "static_arm"].iloc[0])
            row = df[df.method == f"fixed{arm}"].copy()
            row["method"] = "static_val"
            df = pd.concat([df, row], ignore_index=True)
            xf = R / f"entrada292b_lo_{c}_xfer.csv"
            if xf.exists():
                df = pd.concat([df, pd.read_csv(xf)], ignore_index=True)
            self.S[c] = df.set_index("method")
            self.cells.append(c)
            self._holm2(c)

    def _holm2(self, c):
        import itertools
        from scipy import stats
        from analysis.report_entrada292_lo import holm
        ms = [m for m in self.S[c].index if m not in ("fixed0", "fixed1") or True]
        pairs = list(itertools.combinations(ms, 2))
        ps = []
        for a, b in pairs:
            d, sd = self.diff(c, a, b)
            ps.append(2 * (1 - stats.norm.cdf(abs(d) / max(sd, 1e-12))))
        adj = holm(ps)
        for (a, b), q in zip(pairs, adj):
            self.adj[(c, a, b)] = q
            self.adj[(c, b, a)] = q


def predictions(L: Lab2):
    P = []

    def add(pid, prob, text, ok, detail):
        P.append(dict(id=pid, prob=prob, text=text, ok=int(bool(ok)), detail=detail))

    have = set(L.cells)
    if all(c in have for c in HET):
        caps = [L.cap_rand(c, "grg_tuned") for c in HET]
        add("Z1", 0.80, "com qualidade oculta a captura da folga informada pelo GRG ajustado cresce com n (100, 200, 400, 800) em passos de >= 0,01", all(b - a >= 0.01 for a, b in zip(caps, caps[1:])), f"{[round(x, 3) for x in caps]}")
        best = lambda c: max(L.cap_rand(c, m) for m in ("pm_def", "pm_tuned", "ap_def", "ap_tuned"))
        add("Z2", 0.70, "a captura do melhor entre PM e AP com qualidade oculta em n = 800 e' >= a de n = 100 mais 0,10", best("X800") >= best("X40") + 0.10, f"n=100 {best('X40'):.3f}; n=800 {best('X800'):.3f}")
        beat = [m for m in LEARNERS if L.beats("X800", m, "sched_val")]
        add("Z3", 0.35, "com qualidade oculta em n = 800 pelo menos um aprendiz vence o cronograma validado alem da margem (cruzamento)", bool(beat), f"vencem: {beat}; melhor aprendiz {max((L.mean('X800', m), m) for m in LEARNERS)}; cronograma {L.mean('X800', 'sched_val'):.2f}")
        cs = [L.cap_rand(c, "sched_val") for c in HET]
        add("Z5", 0.85, "a captura da folga informada pelo cronograma validado com qualidade oculta e' estavel em n (|n = 800 - n = 100| <= 0,10)", abs(cs[-1] - cs[0]) <= 0.10, f"{[round(x, 3) for x in cs]}")
    if "H800" in have:
        notb = [m for m in LEARNERS if not L.beats("H800", "sched_val", m)]
        add("Z4", 0.90, "sem qualidade oculta em n = 800 o cronograma validado vence todos os aprendizes alem da margem", not notb, f"nao vencidos: {notb}")
        c = L.cap_rand("H800", "grg_tuned")
        add("Z6", 0.50, "o GRG ajustado captura >= 0,40 da folga sobre o aleatorio em H800", c >= 0.40, f"{c:.3f}")
    if "SQ05" in have:
        b1 = [m for m in XL if L.beats("SQ05", m, "x_sched")]
        add("S1", 0.55, "em SQ05 pelo menos um aprendiz com hiperparametros transferidos de H40 vence o cronograma transferido alem da margem", bool(b1), f"vencem: {b1}; cronograma transferido {L.mean('SQ05', 'x_sched'):.2f} (exato {L.exact('SQ05', 'xfer_sched'):.2f})")
        nb = [m for m in XL if not L.beats("SQ05", "static_val", m)]
        add("S2", 0.80, "em SQ05 a acao unica validada na propria classe vence todos os aprendizes transferidos alem da margem", not nb, f"nao vencidos: {nb}")
    if "XN200" in have:
        add("C3b", 0.40, "em XN200 o UCB de janela com constante ajustada vence o UCB1 ajustado alem da margem", L.beats("XN200", "swucb_tuned", "ucb_tuned"), f"dif = {L.diff('XN200', 'swucb_tuned', 'ucb_tuned')[0]:.2f}")
    return P


def main():
    L = Lab2()
    lines, tab = [], []
    for c in [c for c in L.cells if c in HET + HOM + ["SQ2", "SQ05"]]:
        e = L.ex.loc[c]
        lines.append(f"\n===== {c}: n = {int(e.n)}, T = {int(e['T'])}, qualidade oculta = {bool(e.qhet)}; exato: aleatorio {e.rand:.2f} | RLS1 {e.fixed0:.2f} RLS2 {e.fixed1:.2f} | oraculo de classe {e.dyn_class:.2f} informado {e.dyn_informed:.2f}"
                     + ("" if pd.isna(e.get('xfer_sched', np.nan)) else f" | transferidos: acao {e.xfer_static:.2f} mistura {e.xfer_mix:.2f} cronograma {e.xfer_sched:.2f}"))
        lines.append(f"{'metodo':16s} {'media':>8s} {'EP':>6s} {'ganho/aleat.':>13s} {'captura':>8s}  v.aleat v.estat v.sched")
        for m in L.S[c].index:
            if m in ("fixed0", "fixed1", "oracle_inf", "oracle_class") or m.endswith("_def") and c in ("SQ2", "SQ05"):
                continue
            mu, se = L.val(c, m)
            d, sd = L.diff(c, m, "rand")
            fl = "".join("+" if L.beats(c, m, b) else ("-" if L.beats(c, b, m) else "=") if m != b else "." for b in ["rand", "static_val", "sched_val"])
            lines.append(f"{m:16s} {mu:8.2f} {se:6.3f} {d:+8.2f}±{Z * sd:4.2f} {L.cap_rand(c, m):8.2f}   {fl[0]:^7s} {fl[1]:^7s} {fl[2]:^7s}")
            tab.append(dict(cell=c, n=int(e.n), method=m, mean=mu, se=se, gain_vs_rand=d, cap_rand=L.cap_rand(c, m)))
    P = predictions(L)
    lines.append("\n===== PREVISOES =====")
    for p in P:
        lines.append(f"{p['id']:3s} ({int(round(100 * p['prob']))}%) {'OK  ' if p['ok'] else 'FALHOU'}  {p['text']}\n        {p['detail']}")
    lines.append(f"\nprevisoes confirmadas: {sum(p['ok'] for p in P)} de {len(P)}; probabilidade esperada: {sum(p['prob'] for p in P):.1f}")
    (R / "entrada292b_report.txt").write_text("\n".join(lines), encoding="utf-8")
    pd.DataFrame(tab).to_csv(R / "entrada292b_series.csv", index=False)
    pd.DataFrame(P).to_csv(R / "entrada292b_predictions.csv", index=False)
    print("\n".join(lines[-(len(P) * 2 + 4):]))


if __name__ == "__main__":
    main()
