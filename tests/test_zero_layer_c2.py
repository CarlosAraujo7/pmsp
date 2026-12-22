"""
tests/test_zero_layer_c2.py (camada C2 do plano da quinta revisao cega)
=======================================================================
Proposicao (camada nula do historico): com S <= B <= O (melhor politica (t, i), Bayes-otima e oraculo sob uma priori sobre q),
O = S se e so se uma politica (t, i) e' otima para todo q do suporte; entao tambem B = S. No laboratorio a otima para q conhecido
e' o limiar miope de nivel, logo a camada e' nula quando os limiares coincidem entre os q e so pode ser positiva quando diferem.
Os testes conferem os dois lados de forma exata (n = 10, T = 40).
"""
import numpy as np

from pmsp import lo_misspec as MS
from pmsp import lo_ti as TI

N, T = 10, 40
W = np.full(3, 1 / 3)


def _ladder(qv):
    P1q, P2q = MS.truth_tables(N, "mult", qv)
    tabs = MS.tabs_of(P1q, P2q)
    bt = TI.block_of(T, 1)
    O = MS.oracle_value(N, T, P1q, P2q, W)
    B = MS.bayes_optimal_value_tables(N, T, P1q, P2q, W)
    # every level-threshold (t, i) policy: RLS_2 below level k
    thr = [TI.value_only(N, T, tabs, W, (np.arange(N + 1) < k).astype(float)[None, :], bt) for k in range(N + 2)]
    last = [int(np.where(P2q[z] > P1q[z])[0].max(initial=-1)) for z in range(3)]
    return O, B, max(thr), last


def test_zero_layer_when_myopic_thresholds_coincide():
    O, B, S_lb, last = _ladder((1.0, 1.03, 1.06))
    assert len(set(last)) == 1                      # one myopic threshold for every q
    assert abs(O - S_lb) < 1e-9                     # a (t, i) policy reaches the oracle: O = S
    assert S_lb - 1e-9 <= B <= O + 1e-6             # hence B = S = O (B up to the belief-grid interpolation)


def test_positive_gap_when_thresholds_differ():
    O, B, S_lb, last = _ladder((0.3, 1.0, 3.0))
    assert len(set(last)) == 3
    assert O - S_lb > 1.0                           # no single threshold is optimal for every q
    assert B < O - 1.0                              # and the Bayes-optimal policy cannot reach the oracle either


def test_ladder_order():
    for qv in [(1.0, 1.03, 1.06), (0.3, 1.0, 3.0), (0.5, 1.0, 2.0)]:
        O, B, S_lb, _ = _ladder(qv)
        assert S_lb <= B + 1e-6 <= O + 2e-6
