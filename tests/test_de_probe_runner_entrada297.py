"""Testes do executor da Entrada 297 (experiment/run_cycle61_de_probe_entrada297.py): tarefas, sementes distintas por estagio, linhas e retomada."""
import csv

import numpy as np

from experiment import run_cycle61_de_probe_entrada297 as RN


def sphere(x):
    return np.sum(np.asarray(x) ** 2, axis=1)


def test_jobs_cover_functions_instances_seeds_and_probes():
    j = RN.all_jobs("test", ["mix", "fixed"], [50, 100])
    assert len(j) == 24 * 10 * 3 * 2 and len(RN.all_jobs("tune", ["mix"], [100])) == 24 * 5 * 3
    assert {x[2] for x in RN.all_jobs("tune", ["mix"], [100])} == {1, 2, 3, 4, 5} and {x[2] for x in j} == set(range(6, 16))


def test_seeds_are_distinct_across_stages_and_runs():
    s = {RN.seed_of(st, f, i, k) for st in ("tune", "test") for f in range(1, 25) for i in range(1, 16) for k in range(3) if (st == "tune") == (i <= 5)}
    assert len(s) == 24 * 15 * 3


def test_run_job_returns_one_row_per_k_with_the_declared_fields():
    rows = RN.run_job(("tune", 3, 2, 1, "mix", (10, 20)), T=40, NP=20, D=5, problem=(sphere, 0.0))
    assert [r["K"] for r in rows] == [10, 20] and all(set(RN.FIELDS) == set(r) for r in rows)
    assert all(np.isfinite(r[f"lg{B}"]) for r in rows for B in range(5)) and np.isnan(rows[0]["s"])
    fx = RN.run_job(("tune", 3, 2, 1, "fixed", (10,)), T=40, NP=20, D=5, problem=(sphere, 0.0))
    assert np.isnan(fx[0]["s0"]) and np.isfinite(fx[0]["s"])


def test_resume_skips_the_tasks_already_written(tmp_path):
    p = tmp_path / "x.csv"
    rows = RN.run_job(("tune", 1, 1, 0, "mix", (10,)), T=30, NP=20, D=5, problem=(sphere, 0.0))
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=RN.FIELDS)
        w.writeheader()
        w.writerows(rows)
    done = RN.load_done(p)
    assert done == {(1, 1, 0, "mix")}
    jobs = RN.all_jobs("tune", ["mix"], [10])
    left = RN.pending(jobs, done)
    assert len(left) == len(jobs) - 1 and ("tune", 1, 1, 0, "mix", (10,)) not in left
