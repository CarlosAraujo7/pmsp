"""
experiment/run_e_bstar_entrada323b.py (Entrada 323b, POST HOC): conserta as celulas em que o resolvedor da Entrada 323 falhou.
Na bateria registrada, 'spread' com s = 30 passou do limite superior da grade linear, e varios ajustes 'em' cairam fora de [S, O].
  truth/spread: dominio da crenca alargado (+-16 e +-24 em vez de +-10) e a politica simulada como limite inferior
                (o corte de x e y em separado na borda altera a razao entre as duas qualidades que restam);
  em:           os ajustes tem probabilidades ~0 (deslocamentos enormes; alargar nao resolve). Usa-se a grade linear do simplex, G = 30 e 60:
                cada valor e' limite superior de B*, e 2 V(60) - V(30) e' a extrapolacao de primeira ordem.
Um processo, prioridade baixa, retomavel: results/entrada323b_bstar.csv.
"""
import csv
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pmsp import lo_bstar as BS  # noqa: E402
from pmsp import lo_misspec as MS  # noqa: E402
from experiment.run_e_bstar_entrada323 import cells, tables  # noqa: E402

OUT = ROOT / "results" / "entrada323b_bstar.csv"
COLS = ["kind", "cell", "n", "T", "method", "value", "sim", "sim_hw", "seconds"]


def jobs():
    J = []
    for c in cells():
        if not c["name"].startswith("mult_"):
            k = "truth" if "s" not in c else "spread"
            J += [(k, c["name"], c["n"], c["T"], m) for m in ("L16_h0.5", "L16_h0.25", "L24_h0.5")]
        J += [("em", f"{c['name']}_N{N}", c["n"], c["T"], m) for N in (100, 500) for m in ("G30", "G60")]
    return sorted(J, key=lambda j: j[2] * j[3] * (4 if j[4] in ("G60", "L16_h0.25") else 1))


if __name__ == "__main__":
    done = {(r["kind"], r["cell"], r["method"]) for r in csv.DictReader(OUT.open())} if OUT.exists() else set()
    with OUT.open("a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS)
        if not done:
            w.writeheader()
        for kind, cell, n, T, meth in jobs():
            if (kind, cell, meth) in done:
                continue
            t0 = time.time()
            P1, P2, prior = tables(kind, cell, n, T)
            m = hw = float("nan")
            if kind == "em":
                v = float(MS.bayes_optimal_value_tables(n, T, P1, P2, prior, G=int(meth[1:])))
            else:
                L, h = int(meth[1:3]), float(meth.split("_h")[1])
                sim = meth == "L16_h0.5"
                v, pol = BS.solve(n, T, P1, P2, prior, h=h, lim=(-L, L, -L, L), nslices=100 if sim else 0)
                if sim:
                    m, hw = BS.simulate(n, T, P1, P2, prior, pol, 200000, 920_000_000)
            w.writerow(dict(kind=kind, cell=cell, n=n, T=T, method=meth, value=v, sim=m, sim_hw=hw, seconds=time.time() - t0))
            fh.flush()
            print(kind, cell, meth, f"{v:.4f} sim {m:.4f} +- {hw:.4f} {time.time() - t0:.0f}s", flush=True)
