from pmsp import de_host as DH
from pmsp import de_planted as DP


def test_zero_dose_all_policies_coincide_with_the_base_strategy():
    v = {m: DP.run_planted(3, 1, m, 123, "success", 0.0, T=60, NP=40, D=5)[0] for m in ("oracle", "fixed", "rand", "ql_rt", "pm")}
    assert len(set(v.values())) == 1


def test_oracle_plays_k_always_and_dose_hurts_the_others():
    o, h = DP.run_planted(1, 1, "oracle", 5, "success", 0.9, T=100, NP=40, D=5)
    r, hr = DP.run_planted(1, 1, "rand", 5, "success", 0.9, T=100, NP=40, D=5)
    assert h == 1.0 and 0.05 < hr < 0.4 and o < r
