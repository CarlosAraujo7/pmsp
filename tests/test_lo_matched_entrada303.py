"""Testes da Entrada 303: o Bayes-miope com modelo ajustado reproduz o Bayes-miope com tabelas verdadeiras quando o modelo e' o verdadeiro; o B* sob modelo ajustado iguala o B* da Entrada 300 quando o modelo
ajustado e' o verdadeiro; a avaliacao cruzada e' coerente (um modelo errado nao vale mais que o B* verdadeiro); o refinamento em blocos preserva a politica no tempo."""
import numpy as np

from pmsp import lo_bamdp as BA
from pmsp import lo_bayes as LB
from pmsp import lo_ctx as LC
from pmsp import lo_exact as LX
from pmsp import lo_matched as LM
from pmsp import lo_ti as TI

QV = np.array([0.3, 1.0, 3.0])
QP = np.full(3, 1 / 3)


def tables(n):
    Pimp, _ = LX.tables(n, [1, 2])
    return np.ascontiguousarray(Pimp[0]), np.ascontiguousarray(Pimp[1])


def test_myopic_model_with_true_model_equals_bayes_myopic_with_ideal_prior():
    n, T = 40, 600
    P1, P2 = tables(n)
    lp = np.log(QP)
    a, _ = LM.sim_myopic_model(n, T, P1, P2, QV, QP, P1, P2, QV, lp, 300, 5_000_000)
    b = LB.sim_bayes(n, T, P1, P2, QV, QP, QV, lp, LB.AGENTS["myopic"], 0, 0, 300, 5_000_000)
    assert np.allclose(a, b[0])


def test_thompson_model_via_sim_ctx_with_true_model_equals_thompson_with_ideal_prior():
    n, T = 40, 600
    P1, P2 = tables(n)
    lp = np.log(QP)
    flat = np.ones((2, 10))
    a, _ = LC.sim_ctx(n, T, P1, P2, QV, QP, 3, 0, 10, flat, flat, P1, P2, QV, lp, 300, 5_000_000)
    b = LB.sim_bayes(n, T, P1, P2, QV, QP, QV, lp, LB.AGENTS["thompson"], 0, 0, 300, 5_000_000)
    assert np.allclose(a, b[0])


def test_bayes_fit_policy_with_true_model_equals_bstar_and_its_simulation_is_close():
    n, T, G = 30, 400, 30
    P1, P2 = tables(n)
    vf, bits = LM.bayes_fit_policy(n, T, P1, P2, QV, QP, G=G)
    bs = BA.bayes_optimal_value(n, T, QV, QP, G=G)
    assert abs(vf - bs) < 1e-9
    Pqh = np.ascontiguousarray(np.minimum(1.0, QV[:, None] * P2[None, :]))
    sim, _ = LM.sim_policy_bits(n, T, P1, P2, QV, QP, Pqh, np.log(QP), bits, LM.grid_lut(G), G, 20000, 5_000_000)
    se = sim.std() / np.sqrt(len(sim))
    assert abs(sim.mean() - bs) < 0.5 + 3 * se          # grid rounding bias (B* at G = 30 overstates by ~0.1-0.2) plus noise


def test_bayes_fit_policy_bits_match_bstar_policy_at_sampled_times():
    n, T, G = 20, 200, 12
    P1, P2 = tables(n)
    _, bits = LM.bayes_fit_policy(n, T, P1, P2, QV, QP, G=G)
    _, pol = BA.bayes_optimal_value(n, T, QV, QP, G=G, return_policy_at=[0, 50, 199])
    nb = BA.belief_grid(G)[0].shape[0]
    for t in (0, 50, 199):
        act = np.unpackbits(bits[t], axis=1)[:, :nb]
        assert np.array_equal(act, pol[t][:n])


def test_policy_bits_simulation_reduces_to_fixed_arm_when_all_bits_equal():
    n, T, G = 25, 300, 6
    P1, P2 = tables(n)
    nb = BA.belief_grid(G)[0].shape[0]
    Pqh = np.ascontiguousarray(np.minimum(1.0, QV[:, None] * P2[None, :]))
    flat = np.ones((2, 10))
    for arm in (0, 1):
        act = np.full((T, n, nb), bool(arm))
        bits = np.packbits(act, axis=2)
        a, _ = LM.sim_policy_bits(n, T, P1, P2, QV, QP, Pqh, np.log(QP), bits, LM.grid_lut(G), G, 200, 5_000_000)
        b, _ = LC.sim_ctx(n, T, P1, P2, QV, QP, 0, arm, 10, flat, flat, P1, P2, QV, np.log(QP), 200, 5_000_000)
        assert np.allclose(a, b)


def test_upsample_preserves_the_policy_in_time():
    n, T = 20, 2500
    tabs = TI.tables_q(n, QV)
    rng = np.random.default_rng(1)
    pib = rng.random((50, n + 1))
    for B in (100, 250):
        up = LM.upsample(pib, T, B)
        assert abs(TI.value_only(n, T, tabs, QP, pib, TI.block_of(T, 50)) - TI.value_only(n, T, tabs, QP, up, TI.block_of(T, B))) < 1e-10
