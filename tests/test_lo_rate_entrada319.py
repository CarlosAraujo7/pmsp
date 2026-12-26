import json
from pathlib import Path

import numpy as np

from pmsp import lo_rate as LR
from pmsp import lo_scaling as SC
from pmsp import lo_ladder as LL

QV, W = (0.3, 1.0, 3.0), np.full(3, 1 / 3)
R = Path(__file__).resolve().parents[1] / "results"


def test_oracle_matches_entry310():
    e = json.loads((R / "entrada310_mult_c0.4_n200.json").read_text())
    O, S = LR.band(200, 16000, QV, W, int(200 ** 1.25), 200)
    assert abs(O - e["O"]) < 1e-8 and S < O


def test_matches_python_band_when_blocks_nest():
    n, t0 = 40, 40
    T = t0 + 600
    P1, P2 = LL.arrays(n, QV)
    v, _, _ = SC.band_value(n, T, P1, P2, W, t0, 30)
    assert abs(LR.band(n, T, QV, W, t0, 30)[1] - v) < 1e-8
