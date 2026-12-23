"""Entry 316: run_ctx20 with a host selector and success credit reproduces the frozen host run of Entry 314; a segment learner
whose credit makes one strategy dominant in every segment plays it; the time segments follow the cuts of Entry 313."""
import numpy as np

from pmsp import de_ctx20 as CX
from pmsp import de_host as DH


def test_host_learner_with_success_credit_matches_run_de():
    a = CX.run_ctx20(9, 6, "ql_rt", 313_509_060, "success", T=40, NP=20, D=5)["lg"]
    b = DH.run_de(9, 6, "ql_rt", 313_509_060, T=40, NP=20, D=5)["lg"]
    assert abs(a - b) < 1e-12


def test_segments():
    assert [CX.seg_of(t) for t in (0, 199, 200, 399, 400, 599)] == [0, 0, 1, 1, 2, 2]


def test_segment_learners_exploit_the_rewarded_arm():
    for cls in (CX.SegEps, CX.SegUCB):
        sel = cls(5, 1)
        picks = []
        for t in range(600):
            a = sel.select(None, t)
            best = 3 if t < 200 else (1 if t < 400 else 4)
            sel.update(a, 1.0 if a == best else 0.0, None, None, t)
            picks.append(a)
        picks = np.array(picks)
        for g, best in ((0, 3), (1, 1), (2, 4)):
            seg = picks[g * 200 + 100:(g + 1) * 200]
            assert (seg == best).mean() > 0.8, (cls.__name__, g)
