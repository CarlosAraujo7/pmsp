"""Testes da Entrada 305 (pmsp/lo_horizon.py: KG e IDS no laboratorio LeadingOnes com qualidade oculta)."""
import numpy as np
import pytest

from pmsp import lo_bayes as LB
from pmsp import lo_exact as LX
from pmsp import lo_horizon as LH
from pmsp import lo_matched as LM

QV = np.array([0.3, 1.0, 3.0])
QP = np.full(3, 1 / 3)


def _tabs(n):
    Pimp, _ = LX.tables(n, [1, 2])
    return np.ascontiguousarray(Pimp[0]), np.ascontiguousarray(Pimp[1])


def test_myopic_equals_entry303_myopic():
    n, T = 30, 200
    P1, P2 = _tabs(n)
    a = LH.sim_horizon(n, T, P1, P2, QV, QP, P1, P2, QV, np.log(QP), 2, 300, 11)[0]
    b = LM.sim_myopic_model(n, T, P1, P2, QV, QP, P1, P2, QV, np.log(QP), 300, 11)[0]
    assert np.array_equal(a, b)


@pytest.mark.parametrize("agent", [0, 1, 2])
def test_no_uncertainty_reduces_to_oracle(agent):
    """With one atom equal to the true q there is nothing to learn: KG (nu = 0), IDS (g2 = 0, greedy) and myopic all play the oracle."""
    n, T = 30, 200
    P1, P2 = _tabs(n)
    for q in (0.3, 1.0, 3.0):
        qv, qp = np.array([q]), np.array([1.0])
        a = LH.sim_horizon(n, T, P1, P2, qv, qp, P1, P2, qv, np.zeros(1), agent, 200, 5)[0]
        o = LB.sim_bayes(n, T, P1, P2, qv, qp, qv, np.zeros(1), 1, 0, 0, 200, 5)[0]
        assert np.array_equal(a, o)


def test_learners_pair_initial_state_and_beat_nothing_absurd():
    """Values lie between the worse fixed arm and the oracle (loose sanity bounds, true model, n = 30)."""
    n, T = 30, 300
    P1, P2 = _tabs(n)
    o = LB.sim_bayes(n, T, P1, P2, QV, QP, QV, np.log(QP), 1, 0, 0, 2000, 3)[0].mean()
    lo = min(LB.sim_bayes(n, T, P1, P2, QV, QP, QV, np.log(QP), 0, k, 0, 2000, 3)[0].mean() for k in (0, 1))
    for ag in (0, 1, 2):
        v = LH.sim_horizon(n, T, P1, P2, QV, QP, P1, P2, QV, np.log(QP), ag, 2000, 3)[0].mean()
        assert lo - 1.0 < v < o + 1.0


def test_runner_small(monkeypatch, tmp_path):
    import experiment.run_cycle68_lo_horizon_entrada305 as E
    monkeypatch.setattr(E, "NREP_SPREAD", 50)
    monkeypatch.setattr(E, "N_TUNE_SPREAD", 20)
    # the spread task reads results/entrada304_runs_*.npz for validation: provide a fake one in tmp_path
    monkeypatch.setattr(E, "R", tmp_path)
    np.savez(tmp_path / "entrada304_runs_1000_3.npz", myopic=np.zeros(50))
    r = E.task(("spread", (1000, 3.0)))
    assert r == "spread 1000_3"
    import json
    d = json.loads((tmp_path / "entrada305_spread_1000_3.json").read_text())
    assert d["myopic_equal_entry304"] is False and d["nrep"] == 50
    for k in ("kg_true_mean", "ids_true_mean", "myopic_true_mean", "kg_fit3_mean"):
        assert np.isfinite(d[k])
