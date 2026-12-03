"""
analysis/posthoc_entrada297_fixed.py (analise POS HOC da Entrada 297)
=====================================================================
O relatorio registrado da Entrada 297 so' calculou a EFICIENCIA da sonda fixa (so' a estrategia agrupada arm0, sem explorar). Este script calcula, nos mesmos dados registrados (instancias de teste 6-15, K = 200 e encolhimento 0,1
escolhidos no ajuste para a sonda que explora), o GANHO ABSOLUTO da familia da sonda fixa sobre o controle aleatorio por geracao: o compromisso agrupado, o Bayes e o compromisso com o rotulo, por funcao. E' POS HOC (nao foi
previsto) e foi o que motivou a confirmacao registrada da Entrada 298 em instancias novas.
Escreve results/entrada297_posthoc_fixed.csv. Uso: python -m analysis.posthoc_entrada297_fixed
"""
from __future__ import annotations

import pandas as pd

from analysis import report_entrada297_de_probe as AN

R = AN.R


def compute(K=200, shrink=0.1):
    tune = pd.read_csv(R / "de_probe_tune_entrada297.csv")
    test = pd.read_csv(R / "de_probe_test_entrada297.csv")
    fit = AN.fit_family(tune, K, shrink, "fixed")
    fm = AN.eval_runs(test, fit, K, "fixed").groupby("fun").mean(numeric_only=True).reindex(AN.FUNS)
    rand, g293 = AN.external(AN.FUNS)
    out = pd.DataFrame({f"{k}_fixed": rand - fm[k] for k in ("pooled", "bayes", "label", "best")}, index=pd.Index(AN.FUNS, name="fun"))
    out["acc_fixed"] = fm.acc
    out["pooled_single"] = g293.pooled_single
    out["validated_strategy"] = g293.validated_single
    out["sched_val"] = g293.sched_val
    return out


def main():
    o = compute()
    o.to_csv(R / "entrada297_posthoc_fixed.csv")
    pot = o.label_fixed.mean() - o.pooled_fixed.mean()
    net = o.bayes_fixed.mean() - o.pooled_fixed.mean()
    d = o.bayes_fixed - o.pooled_single
    print(f"POS HOC (K = 200, instancias 6-15): compromisso agrupado {o.pooled_fixed.mean():+.3f}, Bayes {o.bayes_fixed.mean():+.3f}, rotulo {o.label_fixed.mean():+.3f}; potencial {pot:+.3f}, liquido {net:+.3f}, eficiencia {net / pot:.3f}; "
          f"Bayes menos a agrupada unica {d.mean():+.3f} (a frente {int((d >= 0.1).sum())}, atras {int((d <= -0.1).sum())}); menos a estrategia validada {(o.bayes_fixed - o.validated_strategy).mean():+.3f}; acuracia {o.acc_fixed.mean():.3f}")


if __name__ == "__main__":
    main()
