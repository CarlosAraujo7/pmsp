"""
analysis/report_entrada292_lo.py (Entrada 292, Ciclo 57)
========================================================
Relatorio do laboratorio LeadingOnes: tabelas por celula, a regra ESTRITA do protocolo (Holm sobre todos os pares da celula E IC90 da diferenca inteiro alem da margem de 0,5 ponto de n; paridade = IC90
dentro da margem), as capturas contra a verdade EXATA (results/entrada292_lo_exact.csv) e a contagem das previsoes pre-registradas (diario, Entrada 292). Escreve results/entrada292_report.txt,
entrada292_table.csv e entrada292_predictions.csv. Uso: python -m analysis.report_entrada292_lo
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
R = ROOT / "results"
M = 0.5        # margem (pontos percentuais de n)
Z = 1.645      # IC90 bilateral
FAM = ["ql_std", "ql_rt", "ucb", "pg", "pm", "ap", "etc"]
LEARNERS = ["rg", "grg_def", "grg_tuned"] + [f + s for f in FAM + ["swucb"] for s in ("_def", "_tuned")]
STANDARD = [f + s for f in FAM for s in ("_def", "_tuned")]
BASE = ["rand", "static_val", "mix_val", "sched_val"]


def holm(pvals):
    """Ajuste de Holm-Bonferroni; devolve p ajustados na ordem original."""
    p = np.asarray(pvals, float)
    o = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i])
        adj[i] = min(1.0, run)
    return adj


class Lab:
    def __init__(self):
        self.ex = pd.read_csv(R / "entrada292_lo_exact.csv").set_index("cell")
        self.S, self.cells, self.adj = {}, [], {}
        for c in self.ex.index:
            f = R / f"entrada292_lo_{c}_summary.csv"
            if not f.exists():
                continue
            df = pd.read_csv(f)
            arm = int(df.loc[df.method == "rand", "static_arm"].iloc[0])
            row = df[df.method == f"fixed{arm}"].copy()
            row["method"] = "static_val"
            df = pd.concat([df, row], ignore_index=True).set_index("method")
            self.S[c] = df
            self.cells.append(c)
            self._holm(c)

    def _holm(self, c):
        ms = [m for m in BASE + ["fixed0", "fixed1", "oracle_class", "oracle_inf"] + LEARNERS if m in self.S[c].index]
        pairs = list(itertools.combinations(ms, 2))
        ps = []
        for a, b in pairs:
            d, sd = self.diff(c, a, b)
            ps.append(2 * (1 - stats.norm.cdf(abs(d) / max(sd, 1e-12))))
        adj = holm(ps)
        for (a, b), q in zip(pairs, adj):
            self.adj[(c, a, b)] = q
            self.adj[(c, b, a)] = q

    def val(self, c, m):
        r = self.S[c].loc[m]
        return float(r["mean"]), float(r["se"])

    def mean(self, c, m):
        return self.val(c, m)[0]

    def diff(self, c, a, b):
        ma, sa = self.val(c, a)
        mb, sb = self.val(c, b)
        return ma - mb, float(np.hypot(sa, sb))

    def beats(self, c, a, b):
        """Regra estrita: a melhor que b alem da margem (Holm < 0,05 e IC90 da diferenca inteiro acima de M)."""
        d, sd = self.diff(c, a, b)
        return bool(d - Z * sd > M and self.adj.get((c, a, b), 1.0) < 0.05)

    def parity(self, c, a, b):
        d, sd = self.diff(c, a, b)
        return bool(abs(d) + Z * sd < M)

    def exact(self, c, key):
        return float(self.ex.loc[c, key])

    def head_rand(self, c):
        """Folga exata sobre o aleatorio: oraculo de classe (ou o informado nas celulas com qualidade oculta) menos aleatorio."""
        top = "dyn_informed" if bool(self.ex.loc[c, "qhet"]) else "dyn_class"
        return self.exact(c, top) - self.exact(c, "rand")

    def cap_rand(self, c, m):
        h = self.head_rand(c)
        return (self.mean(c, m) - self.exact(c, "rand")) / h if h > 1.0 else float("nan")

    def static_best_exact(self, c):
        return max(self.exact(c, "fixed0"), self.exact(c, "fixed1"))

    def cap_static(self, c, m):
        g = self.static_best_exact(c) - self.exact(c, "rand")
        return (self.mean(c, m) - self.exact(c, "rand")) / g if g > 1.0 else float("nan")


def predictions(L: Lab):
    P = []

    def add(pid, prob, text, ok, detail):
        P.append(dict(id=pid, prob=prob, text=text, ok=int(bool(ok)), detail=detail))

    have = set(L.cells)
    # A1 validade do instrumento
    bad = []
    for c in L.cells:
        pairs = [("rand", "rand"), ("fixed0", "fixed0"), ("fixed1", "fixed1"), ("oracle_class", "dyn_class")]
        if bool(L.ex.loc[c, "qhet"]):
            pairs.append(("oracle_inf", "dyn_informed"))
        for m, k in pairs:
            mu, se = L.val(c, m)
            if abs(mu - L.exact(c, k)) > 4 * se + 0.05:
                bad.append((c, m, round(mu, 3), round(L.exact(c, k), 3)))
    add("A1", 0.97, "o simulador reproduz os valores exatos (aleatorio, bracos fixos, oraculos) a menos de 4 EP + 0,05 em todas as celulas", not bad, f"falhas: {bad}")
    # A2 cronograma validado captura a folga dinamica nas homogeneas
    det, ok = [], True
    for c, thr in [("H25", 0.70), ("H40", 0.90), ("N200", 0.90)]:
        if c in have:
            sb = L.static_best_exact(c)
            cap = (L.mean(c, "sched_val") - sb) / (L.exact(c, "dyn_class") - sb)
            det.append((c, round(cap, 3), thr))
            ok &= cap >= thr
    add("A2", 0.70, "o cronograma de uma troca validado no ajuste captura >= 70% (H25) e >= 90% (H40, N200) da folga dinamica sobre a melhor ação única", ok, f"{det}")
    # A3 a estatica validada perde para o aleatorio quando o melhor braco muda
    det, ok = [], True
    for c in ["H40", "N200"]:
        if c in have:
            b = L.beats(c, "rand", "static_val")
            det.append((c, b, round(L.diff(c, "rand", "static_val")[0], 2)))
            ok &= b
    add("A3", 0.90, "em H40 e N200 o aleatorio vence a acao unica validada alem da margem", ok, f"{det}")
    # B1 RG sem sinal de aprendizado
    det, ok = [], True
    for c in ["H25", "H40", "N200"]:
        if c in have:
            p = L.parity(c, "rg", "rand")
            det.append((c, p, round(L.diff(c, "rg", "rand")[0], 2)))
            ok &= p
    add("B1", 0.60, "o Random Gradient (tau = 1) esta' em paridade com o aleatorio em H25, H40 e N200", ok, f"{det}")
    # B2 GRG ajustado ganha do aleatorio
    det, ok = [], True
    for c in ["H25", "H40", "N200", "X25", "X40"]:
        if c in have:
            b = L.beats(c, "grg_tuned", "rand")
            det.append((c, b, round(L.diff(c, "grg_tuned", "rand")[0], 2)))
            ok &= b
    add("B2", 0.75, "o GRG ajustado vence o aleatorio alem da margem em H25, H40, N200, X25 e X40", ok, f"{det}")
    # B3 GRG vence a acao unica validada
    det, ok = [], True
    for c in ["H40", "N200"]:
        if c in have:
            b = L.beats(c, "grg_tuned", "static_val")
            det.append((c, b, round(L.diff(c, "grg_tuned", "static_val")[0], 2)))
            ok &= b
    add("B3", 0.85, "o GRG ajustado vence a acao unica validada alem da margem em H40 e N200", ok, f"{det}")
    # B4 captura >= 40% da folga sobre o aleatorio
    det, ok = [], True
    for c in ["H40", "N200"]:
        if c in have:
            cp = L.cap_rand(c, "grg_tuned")
            det.append((c, round(cp, 3)))
            ok &= cp >= 0.40
    add("B4", 0.65, "o GRG ajustado captura >= 40% da folga exata sobre o aleatorio em H40 e N200", ok, f"{det}")
    # B5 o cronograma validado vence o melhor aprendiz online nas homogeneas
    det, ok = [], True
    for c in ["H40", "N200"]:
        if c in have:
            b = L.beats(c, "sched_val", "grg_tuned")
            det.append((c, b, round(L.diff(c, "sched_val", "grg_tuned")[0], 2)))
            ok &= b
    add("B5", 0.80, "em H40 e N200 o cronograma validado vence o GRG ajustado alem da margem", ok, f"{det}")
    # B6 com heterogeneidade oculta o GRG vence o cronograma em pelo menos uma celula
    det, ok = [], False
    for c in ["X25", "X40"]:
        if c in have:
            b = L.beats(c, "grg_tuned", "sched_val")
            det.append((c, b, round(L.diff(c, "grg_tuned", "sched_val")[0], 2)))
            ok |= b
    add("B6", 0.40, "em X25 ou X40 o GRG ajustado vence o cronograma validado alem da margem", ok, f"{det}")
    # C1 aprendizes padrao capturam <= 25%
    det, ok = {}, True
    for c in ["H40", "N200"]:
        if c in have:
            mx = max((L.cap_rand(c, m), m) for m in STANDARD)
            det[c] = (round(mx[0], 3), mx[1])
            ok &= mx[0] <= 0.25
    add("C1", 0.70, "em H40 e N200 nenhum dos sete aprendizes padrao (padrao ou ajustado) captura mais de 25% da folga sobre o aleatorio", ok, f"{det}")
    # C2 pelo menos 4 das 7 familias ajustadas nao vencem o aleatorio em H40
    if "H40" in have:
        nb = [f for f in FAM if not L.beats("H40", f + "_tuned", "rand")]
        add("C2", 0.70, "em H40 pelo menos 4 das 7 familias padrao ajustadas NAO vencem o aleatorio alem da margem", len(nb) >= 4, f"{len(nb)} familias: {nb}")
    # C3 janela deslizante vence UCB1 estacionario
    if "H40" in have:
        b = L.beats("H40", "swucb_tuned", "ucb_tuned")
        add("C3", 0.45, "em H40 o UCB de janela deslizante ajustado vence o UCB1 ajustado alem da margem", b, f"dif = {L.diff('H40', 'swucb_tuned', 'ucb_tuned')[0]:.2f}")
    # D1 sem folga dinamica
    if "H10" in have:
        notbeat = [m for m in LEARNERS if L.beats("H10", m, "sched_val")]
        mxc = max((L.cap_static("H10", m), m) for m in LEARNERS)
        add("D1", 0.85, "em H10 nenhum aprendiz vence o cronograma validado alem da margem e nenhum captura >= 80% do ganho estatico sobre o aleatorio", (not notbeat) and mxc[0] < 0.8, f"vencem: {notbeat}; maior captura estatica {mxc[0]:.3f} ({mxc[1]})")
    # D2 credito proxy
    det, ok = [], True
    for h, p in [("H25", "P25"), ("H40", "P40")]:
        if h in have and p in have:
            gh = L.mean(h, "grg_tuned") - L.mean(h, "rand")
            gp = L.mean(p, "grg_tuned") - L.mean(p, "rand")
            nb = not L.beats(p, "grg_tuned", "rand")
            det.append((p, nb, round(gh, 2), round(gp, 2)))
            ok &= nb and (gh - gp >= 2.0)
    add("D2", 0.90, "com o credito proxy (nao-pior) o GRG ajustado nao vence o aleatorio alem da margem e perde >= 2 pontos de ganho contra o credito alinhado (P25 vs H25, P40 vs H40)", ok, f"{det}")
    # D3 bracos estacionarios
    if "S40" in have:
        notbeat = [m for m in LEARNERS if L.beats("S40", m, "static_val")]
        mxc = max((L.cap_static("S40", m), m) for m in LEARNERS)
        add("D3", 0.75, "em S40 nenhum aprendiz vence a acao validada alem da margem e o melhor captura <= 70% do ganho estatico sobre o aleatorio", (not notbeat) and mxc[0] <= 0.70, f"vencem: {notbeat}; maior captura estatica {mxc[0]:.3f} ({mxc[1]})")
    # D4 teto
    if "H60" in have:
        mx = max((L.mean("H60", m) - L.mean("H60", "rand"), m) for m in LEARNERS)
        add("D4", 0.95, "em H60 (teto) nenhum aprendiz ganha mais de 1,5 ponto sobre o aleatorio", mx[0] < 1.5, f"maior ganho {mx[0]:.2f} ({mx[1]})")
    # E1 escala
    if "H40" in have and "N200" in have:
        a, b = L.cap_rand("N200", "grg_tuned"), L.cap_rand("H40", "grg_tuned")
        add("E1", 0.65, "a captura do GRG ajustado em N200 e' >= a de H40 menos 0,05", a >= b - 0.05, f"N200 {a:.3f}; H40 {b:.3f}")
    return P


def main():
    L = Lab()
    lines = []
    tab = []
    for c in L.cells:
        e = L.ex.loc[c]
        lines.append(f"\n===== {c}: n = {int(e.n)}, T = {int(e['T'])}, c = {e.c}, credito = {'proxy' if int(e.credit) else 'alinhado'}, qualidade oculta = {bool(e.qhet)} =====")
        lines.append(f"exato: aleatorio {e.rand:.2f} | RLS1 {e.fixed0:.2f} RLS2 {e.fixed1:.2f} | mistura {e.mix:.2f} (q={e.mix_q:.2f}) | cronograma {e.sched:.2f} | dinamico de classe {e.dyn_class:.2f} informado {e.dyn_informed:.2f}")
        lines.append(f"{'metodo':14s} {'media':>8s} {'EP':>6s} {'ganho/aleat.':>13s} {'capt.alea':>9s} {'capt.est.':>9s}  v.aleat v.estat v.sched | part.braco1 (<n/2, >=n/2)")
        for m in BASE + ["fixed0", "fixed1", "oracle_class", "oracle_inf"] + LEARNERS:
            if m not in L.S[c].index:
                continue
            mu, se = L.val(c, m)
            d, sd = L.diff(c, m, "rand")
            r = L.S[c].loc[m]
            fl = "".join("+" if L.beats(c, m, b) else ("-" if L.beats(c, b, m) else "=") if m != b else "." for b in ["rand", "static_val", "sched_val"])
            lines.append(f"{m:14s} {mu:8.2f} {se:6.3f} {d:+8.2f}±{Z * sd:4.2f} {L.cap_rand(c, m):9.2f} {L.cap_static(c, m):9.2f}   {fl[0]:^7s} {fl[1]:^7s} {fl[2]:^7s} | {float(r['share1_lo']):.2f} {float(r['share1_hi']):.2f}")
            tab.append(dict(cell=c, method=m, mean=mu, se=se, gain_vs_rand=d, cap_rand=L.cap_rand(c, m), cap_static=L.cap_static(c, m), exact_rand=float(e.rand), exact_dyn_class=float(e.dyn_class),
                            exact_dyn_informed=float(e.dyn_informed), share1_lo=float(r["share1_lo"]), share1_hi=float(r["share1_hi"])))
    P = predictions(L)
    lines.append("\n===== PREVISOES =====")
    for p in P:
        lines.append(f"{p['id']:3s} ({int(round(100 * p['prob']))}%) {'OK  ' if p['ok'] else 'FALHOU'}  {p['text']}\n        {p['detail']}")
    lines.append(f"\nprevisoes confirmadas: {sum(p['ok'] for p in P)} de {len(P)}; probabilidade esperada: {sum(p['prob'] for p in P):.1f}")
    (R / "entrada292_report.txt").write_text("\n".join(lines), encoding="utf-8")
    pd.DataFrame(tab).to_csv(R / "entrada292_table.csv", index=False)
    pd.DataFrame(P).to_csv(R / "entrada292_predictions.csv", index=False)
    print("\n".join(lines[-(len(P) * 2 + 4):]))


if __name__ == "__main__":
    main()
