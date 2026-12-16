"""Testes da Entrada 304: a proposicao (se uma politica (t, i) e' otima para todo q, a camada do historico e o valor da informacao perfeita sao nulos) no caso degenerado s = 1, a ordem da escada
(cronograma <= (t, i) <= B* <= oraculo, a menos do vies da grade) num modelo pequeno com espalhamento grande, e a tarefa da bateria num tamanho reduzido (sem gravar em results/)."""
import json

import numpy as np

from pmsp import lo_bamdp as BA
from pmsp import lo_exact as LX
from pmsp import lo_ti as TI


def ladder(n, T, QV, nblocks=10, iters=40):
    QP = np.full(len(QV), 1 / len(QV))
    Pl = [LX.tables(n, (1, 2), q1=float(q))[0] for q in QV]
    L = LX.class_ladder(n, T, Pl, QP, n_switch=41)
    sched, (a1, a2, sw) = L["switch_time"]
    tabs = TI.tables_q(n, QV)
    J = max(TI.ascend(n, T, tabs, QP, p0, nblocks, iters=iters)[0] for p0 in (TI.start_schedule(n, nblocks, T, float(a1), float(a2), int(sw)), TI.start_class_myopic(n, nblocks, QV, QP)))
    return sched, J, BA.bayes_optimal_value(n, T, QV, QP, G=12), L["dynamic_informed"]


def test_no_spread_means_no_value_of_history_nor_of_perfect_information():
    sched, ti, b, orc = ladder(30, 300, np.array([1.0, 1.0, 1.0]))
    assert abs(b - orc) < 1e-9 and abs(ti - orc) < 1e-3


def test_ladder_order_with_a_large_spread():
    sched, ti, b, orc = ladder(30, 300, np.array([1 / 10, 1.0, 10.0]))
    assert sched <= ti + 1e-9 and ti <= b + 0.2 and b <= orc + 1e-9 and orc - ti > 0.5


def test_task_runs_on_a_reduced_size(tmp_path, monkeypatch):
    import experiment.run_cycle67_lo_spread_entrada304 as M
    monkeypatch.setattr(M, "R", tmp_path)
    monkeypatch.setattr(M, "N", 20)
    monkeypatch.setattr(M, "NREP", 200)
    monkeypatch.setattr(M, "N_TUNE", 50)
    monkeypatch.setattr(M, "ITERS", 5)
    t = M.task((200, 10.0))
    out = json.loads((tmp_path / f"entrada304_cell_{t}.json").read_text())
    assert out["schedule"] <= out["ti"] + 1e-9 <= out["oracle"] + 1e-9 and out["bstar"] <= out["oracle"] + 1e-9
    for k in ("thompson_mean", "myopic_mean", "bstar_fit3_mean"):
        assert 0.0 <= out[k] <= 100.0
