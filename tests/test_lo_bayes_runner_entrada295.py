"""Testes do executor da Entrada 295 (experiment/run_cycle60_lo_bayes_entrada295.py): especificacao das celulas, lista de tarefas e uma tarefa pequena."""
import numpy as np

from experiment import run_cycle60_lo_bayes_entrada295 as RUN


def test_cell_specs():
    assert RUN.cell_spec("X40") == (100, 4000) and RUN.cell_spec("X25") == (100, 2500)
    assert RUN.cell_spec("X10") == (100, 1000) and RUN.cell_spec("X60") == (100, 6000)
    assert RUN.cell_spec("XN200") == (200, 16000) and RUN.cell_spec("X400") == (400, 64000) and RUN.cell_spec("X800") == (800, 256000)
    assert RUN.cell_spec("X1600") == (1600, 1_024_000)


def test_task_list(monkeypatch):
    monkeypatch.setattr(RUN, "stored_runs", lambda name: {"rand": np.zeros(100)})
    tasks = RUN.bayes_tasks()
    assert len(tasks) == 8 * 2 + 2 * 4
    assert {t[0] for t in tasks} == set(RUN.HET_CELLS)
    assert sum(1 for t in tasks if t[2] != "ideal") == 8 and all(t[0] in RUN.ROBUST_CELLS for t in tasks if t[2] != "ideal")
    assert all(t[3] == 100 for t in tasks)


def test_small_task_runs(monkeypatch):
    monkeypatch.setattr(RUN, "cell_spec", lambda name: (30, 300))
    row, fin = RUN.bayes_task(("X40", "thompson", "fine", 20))
    assert row["cell"] == "X40" and row["nrep"] == 20 and len(fin) == 20 and 0.0 <= row["a1_share"] <= 1.0 and 0.0 <= row["ptrue"] <= 1.0
    row2, fin2 = RUN.bayes_task(("X40", "thompson", "fine", 20))
    assert np.array_equal(fin, fin2)
