"""experiment/run_d_phase_entrada326.py (Entrada 326, passo D): efeito plantado por fase (doses 0.25, 0.5, 0.75, 0.9) e constante (0.25 e 0.75; 0.5 e 0.9 ja' estao na Entrada 322, mesmas sementes).
Credito: taxa de sucesso. 24 funcoes, instancias 6-10, 2 sementes. 1 processo, retomavel."""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pmsp import de_planted_phase as PP  # noqa: E402

OUT = ROOT / "results" / "entrada326_phase.csv"
BASE = ["oracle", "rand", "ql_std", "ql_rt", "ucb", "pg", "pm", "ap", "etc"]
ARMS = BASE + ["seg_eps", "seg_ucb", "etc_restart"]
CONDS = [("phase", d) for d in (0.9, 0.5, 0.75, 0.25)] + [("const", d) for d in (0.75, 0.25)]
COLS = ["design", "delta", "fun", "inst", "seed_i"] + [x for m in ARMS for x in (m, f"h_{m}")]

if __name__ == "__main__":
    done = {(r["design"], float(r["delta"]), int(r["fun"]), int(r["inst"]), int(r["seed_i"])) for r in csv.DictReader(OUT.open())} if OUT.exists() else set()
    with OUT.open("a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS)
        if not done:
            w.writeheader()
        for inst in range(6, 11):
            for si in range(2):
                for fun in range(1, 25):
                    for design, delta in CONDS:
                        if (design, delta, fun, inst, si) in done:
                            continue
                        row = dict(design=design, delta=delta, fun=fun, inst=inst, seed_i=si)
                        for m in (ARMS if design == "phase" else BASE):
                            row[m], row[f"h_{m}"] = PP.run(fun, inst, m, 322_000_000 + 1000 * fun + 10 * inst + si, "success", delta, design)
                        w.writerow(row)
                        fh.flush()
                print("inst", inst, "seed", si, flush=True)
