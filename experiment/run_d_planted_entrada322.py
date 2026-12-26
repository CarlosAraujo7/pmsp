"""experiment/run_d_planted_entrada322.py (Entrada 322, camada D2): controle positivo no DE, D = 20, T = 600. 1 processo, retomavel."""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pmsp import de_planted as DP  # noqa: E402

OUT = ROOT / "results" / "entrada322_planted.csv"
HOST = ["ql_std", "ql_rt", "ucb", "pg", "pm", "ap", "etc"]
ARMS = [("oracle", "success"), ("fixed", "success"), ("rand", "success")] + [(m, c) for c in ("success", "log_incumbent", "rel_incumbent") for m in HOST]
COLS = ["delta", "fun", "inst", "seed_i"] + [x for m, c in ARMS for x in (f"{m}|{c}", f"h_{m}|{c}")]
done = set()
if OUT.exists():
    done = {(float(r["delta"]), int(r["fun"]), int(r["inst"]), int(r["seed_i"])) for r in csv.DictReader(OUT.open())}
with OUT.open("a", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=COLS)
    if not done:
        w.writeheader()
    for inst in range(6, 11):
        for si in range(2):
            for fun in range(1, 25):
                for delta in (0.9, 0.5):
                    if (delta, fun, inst, si) in done:
                        continue
                    seed = 322_000_000 + 1000 * fun + 10 * inst + si
                    row = dict(delta=delta, fun=fun, inst=inst, seed_i=si)
                    for m, c in ARMS:
                        row[f"{m}|{c}"], row[f"h_{m}|{c}"] = DP.run_planted(fun, inst, m, seed, c, delta)
                    w.writerow(row)
                    fh.flush()
            print("inst", inst, "seed", si, flush=True)
