"""Entry 314: the learners run on the same runs as Entry 313. A fixed strategy run through de_host.run_de with the seed of an
Entry 313 row reproduces that row's lg[A,A,A] exactly (same initial population and generator stream)."""
import pandas as pd
from pathlib import Path

from pmsp import de_host as DH

R = Path(__file__).resolve().parents[1] / "results"


def test_pairing_with_entry313():
    B = pd.read_csv(R / "entrada313_bracket3.csv")
    for fun, inst, stage, A in [(1, 6, "test", 0), (9, 2, "tune", 3)]:
        row = B[(B.fun == fun) & (B.inst == inst) & (B.stage == stage) & (B.seed_i == 0)].iloc[0]
        lg = DH.run_de(fun, inst, f"arm{A}", int(row.seed), T=600, NP=100, D=20)["lg"]
        assert abs(lg - row[f"lg{A}{A}{A}"]) < 1e-12, (fun, inst, lg, row[f"lg{A}{A}{A}"])
