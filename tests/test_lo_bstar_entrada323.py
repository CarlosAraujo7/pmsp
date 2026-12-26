"""Entrada 323: o resolvedor de B* em log-razoes contra (a) a recursao exata sem grade, (b) o oraculo com prior quase concentrada, (c) o limite superior da grade linear, (d) a simulacao com crenca exata."""
import numpy as np
import pytest

from pmsp import lo_bamdp as BA
from pmsp import lo_bstar as BS
from pmsp import lo_drift as DR
from pmsp import lo_ladder as LL
from tests.test_lo_bamdp import exact_bayes_optimal, informed_value

Q, W = [0.3, 1.0, 3.0], [1 / 3, 1 / 3, 1 / 3]


def tabs(n):
    return LL.arrays(n, tuple(Q))


@pytest.mark.parametrize("n,T", [(6, 8), (7, 9)])
def test_matches_exact_recursion(n, T):
    ex = exact_bayes_optimal(n, T, Q, W)
    P1, P2 = tabs(n)
    e = [abs(BS.solve(n, T, P1, P2, W, h=h)[0] - ex) for h in (0.5, 0.25, 0.125)]
    assert e[2] < 0.005 and e[1] < 0.02, e


def test_concentrated_prior_is_the_oracle():
    n, T = 20, 300
    P1, P2 = tabs(n)
    for k, q in enumerate(Q):
        w = np.full(3, 1e-6); w[k] = 1.0
        assert abs(BS.solve(n, T, P1, P2, w, h=0.25, lim=(-20, 20, -20, 20))[0] - informed_value(n, T, q)) < 0.01


def test_below_the_linear_grid_and_reached_by_the_simulated_policy():
    n, T = 30, 300
    P1, P2 = tabs(n)
    v, pol = BS.solve(n, T, P1, P2, W, h=0.25, nslices=60)
    assert v <= BA.bayes_optimal_value(n, T, Q, W, G=60) + 1e-6            # a interpolacao linear da funcao convexa e' limite superior
    m, hw = BS.simulate(n, T, P1, P2, W, pol, 60000, 1)
    assert abs(m - v) < 3 * hw / 1.645 + 0.02, (m, hw, v)


def test_drift_reduces_to_static_and_stays_below_the_linear_grid():
    n, T = 20, 200
    P1, P2 = tabs(n)
    s = BS.solve(n, T, P1, P2, W, h=0.25)[0]
    assert abs(BS.solve(n, T, P1, P2, W, h_switch=1e-12, h=0.25)[0] - s) < 0.01
    hs = 4 / T
    v, pol = BS.solve(n, T, P1, P2, W, h_switch=hs, h=0.25, nslices=50)
    assert v <= DR.bayes_optimal_drift(n, T, P1, P2, W, hs, G=60) + 1e-6
    m, hw = BS.simulate(n, T, P1, P2, W, pol, 60000, 1, h_switch=hs)
    assert abs(m - v) < 3 * hw / 1.645 + 0.02, (m, hw, v)
