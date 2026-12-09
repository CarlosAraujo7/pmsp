"""Testes da Entrada 301: as 25 politicas de dois segmentos na mesma execucao (pmsp/de_bracket.py) e o relatorio (k-NN e limites)."""
import numpy as np

from analysis import report_entrada301_bracket as REP
from pmsp import de_bracket as BR
from pmsp import de_host as DH


def test_diagonal_reproduces_the_fixed_strategy_run_of_the_frozen_host():
    for fun in (1, 15):
        row = BR.bracket_run(fun, 1, 12345, T=40, s=20)
        for A in range(5):
            ref = DH.run_de(fun, 1, f"arm{A}", 12345, T=40)["lg"]
            assert abs(row[f"lg{A}{A}"] - ref) < 1e-12


def test_hindsight_minimum_bounds_every_two_segment_choice_and_features_are_finite():
    row = BR.bracket_run(8, 2, 777, T=30, s=10)
    L = BR.lg_matrix(row)
    assert L.shape == (5, 5) and np.isfinite(L).all() and L.min() <= L.min(axis=1).min()
    for A in range(5):
        assert all(np.isfinite(row[f"f{A}_{c}"]) for c in REP.FEATS)


def test_knn_choice_picks_the_continuation_of_the_nearest_tuning_runs():
    Xtr = np.array([[0.0, 0.0], [0.1, 0.0], [5.0, 5.0], [5.1, 5.0]])
    Ytr = np.array([[1.0, 0.0, 2.0], [1.0, 0.0, 2.0], [0.0, 3.0, 3.0], [0.0, 3.0, 3.0]])
    ch = REP.knn_choice(Xtr, Ytr, np.array([[0.05, 0.0], [5.05, 5.0]]), k=2)
    assert list(ch) == [1, 0]
