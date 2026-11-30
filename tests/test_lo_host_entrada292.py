"""Testes de pmsp/lo_host.py (Entrada 292): o simulador compilado reproduz os valores EXATOS de pmsp/lo_exact.py (bracos fixos, aleatorio, mistura, cronograma, oraculos, qualidade oculta) e cada
aprendiz concentra as decisoes no braco que melhora, num ambiente deterministico."""
import numpy as np
import pytest

from pmsp import lo_exact as E
from pmsp import lo_host as H

HP0 = np.zeros(6)


def _hp(*v):
    h = np.zeros(6)
    for i, x in enumerate(v):
        h[i] = x
    return h


def _run(n, T, Pimp, Pnw, agent, hp, credit=0, nrep=20000, seed=1000, Pclass=None, qvals=(1.0,), qprob=(1.0,)):
    K = Pimp.shape[0]
    return H.sim_runs(n, T, K, Pimp, Pnw, Pimp if Pclass is None else Pclass, np.asarray(qvals, float), np.asarray(qprob, float), H.NAMES[agent] if isinstance(agent, str) else agent, hp, credit, nrep, seed)


def _check(final, exact, tol=0.03):
    se = final.std() / np.sqrt(len(final))
    assert abs(final.mean() - exact) < 4 * se + tol, (final.mean(), exact, se)


def test_simulator_matches_exact_homogeneous():
    n, T = 50, 1000
    Pimp, Pnw = E.tables(n, [1, 2])
    K = 2
    ex = lambda pol: E.value(n, E.forward(n, T, Pimp, pol))
    _check(_run(n, T, Pimp, Pnw, "fixed", _hp(0))[0], ex(E.pol_fixed(K, n, 0)))
    _check(_run(n, T, Pimp, Pnw, "fixed", _hp(1))[0], ex(E.pol_fixed(K, n, 1)))
    _check(_run(n, T, Pimp, Pnw, "rand", HP0)[0], ex(E.pol_random(K, n)))
    _check(_run(n, T, Pimp, Pnw, "mix", _hp(0.3))[0], ex(E.pol_mix(K, n, [0.3, 0.7])))
    _check(_run(n, T, Pimp, Pnw, "sched", _hp(1, 0, 400))[0], ex(E.pol_switch_time(K, n, 1, 0, 400)))
    _check(_run(n, T, Pimp, Pnw, "oracle_inf", HP0)[0], ex(E.pol_dynamic(K, n, Pimp)))
    _check(_run(n, T, Pimp, Pnw, "oracle_class", HP0)[0], ex(E.pol_dynamic(K, n, Pimp)))


def test_simulator_matches_exact_hidden_quality():
    n, T = 50, 1000
    qs, ws = [0.5, 1.0, 2.0], [1 / 3, 1 / 3, 1 / 3]
    Pl = [E.tables(n, [1, 2], q1=q)[0] for q in qs]
    P0, N0 = E.tables(n, [1, 2])
    Pbar = sum(w * P for w, P in zip(ws, Pl))
    K = 2
    exfix = sum(w * E.value(n, E.forward(n, T, P, E.pol_fixed(K, n, 1))) for w, P in zip(ws, Pl))
    _check(_run(n, T, P0, N0, "fixed", _hp(1), qvals=qs, qprob=ws, nrep=40000)[0], exfix)
    exinf = sum(w * E.value(n, E.forward(n, T, P, E.pol_dynamic(K, n, P))) for w, P in zip(ws, Pl))
    _check(_run(n, T, P0, N0, "oracle_inf", HP0, qvals=qs, qprob=ws, nrep=40000)[0], exinf)
    excl = sum(w * E.value(n, E.forward(n, T, P, E.pol_dynamic(K, n, Pbar))) for w, P in zip(ws, Pl))
    _check(_run(n, T, P0, N0, "oracle_class", HP0, qvals=qs, qprob=ws, nrep=40000, Pclass=Pbar)[0], excl)


LEARNERS = [("grg", _hp(3), 0.9), ("ql_std", _hp(0.1, 0.05), 0.75), ("ql_rt", _hp(0.1, 0.05), 0.75), ("ucb", _hp(1.4142), 0.55), ("pg", _hp(0.1), 0.6),
            ("pm", _hp(0.3, 0.05), 0.75), ("ap", _hp(0.1, 0.3, 0.05), 0.75), ("etc", _hp(20), 0.9), ("swucb", _hp(200, 1.0), 0.55)]


@pytest.mark.parametrize("name,hp,thr", LEARNERS)
def test_learner_concentrates_on_the_arm_that_improves(name, hp, thr):
    n, T, K = 5000, 600, 2
    Pimp = np.zeros((K, n + 1)); Pimp[1, :n] = 1.0
    Pnw = Pimp.copy()
    out = _run(n, T, Pimp, Pnw, name, hp, nrep=200, seed=77)
    share = float((out[2].sum() / out[3].sum()))
    assert share > thr, (name, share)


def test_proxy_credit_makes_patience_learner_sticky():
    n, T, K = 5000, 600, 2
    Pimp = np.zeros((K, n + 1)); Pimp[1, :n] = 1.0
    Pnw = np.ones((K, n + 1))                 # os dois bracos sao 'nao-pior' sempre
    out = _run(n, T, Pimp, Pnw, "grg", _hp(3), credit=1, nrep=400, seed=5)
    share = float((out[2].sum() / out[3].sum()))
    assert 0.3 < share < 0.7
    # com credito alinhado o mesmo aprendiz acha o braco 1
    out2 = _run(n, T, Pimp, Pnw, "grg", _hp(3), credit=0, nrep=400, seed=5)
    assert float(out2[2].sum() / out2[3].sum()) > 0.9


def test_lazy_pool_static_arm_is_dominant():
    n, T = 50, 1000
    Pimp, Pnw = E.tables(n, [1, 1], lazy=[1.0, 0.5])
    f = _run(n, T, Pimp, Pnw, "fixed", _hp(0))[0].mean()
    g = _run(n, T, Pimp, Pnw, "fixed", _hp(1))[0].mean()
    assert f > g
