"""Checagens numericas dos passos de cec/proofs_v17.tex que nao tinham teste (calculo exato por distribuicao, sem simulacao)."""
import numpy as np


def kernel(n, rho):
    """Matriz de transicao com probabilidade de melhora rho[i], i < n."""
    K = np.zeros((n + 1, n + 1))
    K[n, n] = 1
    for i in range(n):
        K[i, i] = 1 - rho[i]
        for k in range(i + 1, n):
            K[i, k] = rho[i] * 2.0 ** -(k - i)
        K[i, n] += rho[i] * 2.0 ** -(n - i - 1)
    return K


def p2(n, q):
    return 2 * q * (n - np.arange(n) - 1) / (n * (n - 1))


def start(n):
    m = 2.0 ** -(np.arange(n + 1) + 1)
    m[n] = 2.0 ** -n
    return m


def test_lemma_a_order_and_mean_jump():
    for n in (8, 20, 60):
        for q in (0.3, 1.0, 3.0):
            K = kernel(n, np.maximum(1 / n, p2(n, q)))
            assert np.allclose(K.sum(1), 1)
            tail = K[:, ::-1].cumsum(1)[:, ::-1]
            assert (np.diff(tail, axis=0) > -1e-12).all()                # nucleo estocasticamente monotono
        J = (kernel(n, np.ones(n)) @ np.arange(n + 1) - np.arange(n + 1))[:n]
        assert np.allclose(J, 2 - 2.0 ** -(n - np.arange(n) - 1.0))


def test_lemma_a_cost_of_errors_with_and_without_drift():
    rng = np.random.default_rng(0)
    n, T = 30, 400
    x = np.arange(n + 1)
    for trial in range(30):
        path = np.full(T, rng.choice([0.3, 1.0, 3.0])) if trial % 2 else np.repeat(rng.choice([0.3, 1.0, 3.0], 8), T // 8)
        X, Y, bound = start(n), start(n), 0.0
        for q in path:
            p = p2(n, q)
            r = np.maximum(1 / n, p)
            u = rng.integers(0, 2, n) if trial % 3 else rng.random(n)    # politica (t, i) arbitraria
            a = u * p + (1 - u) / n
            bound += 2 * (X[:n] * (r - a)).sum()
            X, Y = X @ kernel(n, a), Y @ kernel(n, r)
            assert (np.cumsum(X) >= np.cumsum(Y) - 1e-12).all()          # X abaixo de Y em ordem estocastica
        loss = (Y - X) @ x
        assert -1e-9 <= loss <= bound + 1e-9


def test_levels_are_visited_with_probability_one_half():
    n = 40
    v = start(n)
    K = kernel(n, np.ones(n))
    visits = np.zeros(n + 1)
    for _ in range(n + 1):
        visits += v
        v = v @ K
    assert np.allclose(visits[:n], 0.5)


def test_bhattacharyya_bound():
    for n in (20, 200, 2000):
        for q, q2 in ((0.3, 1.0), (0.3, 3.0), (1.0, 3.0)):
            a, b = p2(n, q), p2(n, q2)
            ok = b > 1 / n
            bc = np.sqrt(a * b) + np.sqrt((1 - a) * (1 - b))
            assert (bc[ok] <= 1 - 0.5 * (1 - np.sqrt(q / q2)) ** 2 / n + 1e-15).all()


def test_separation_of_trajectories_is_linear_in_time():
    c, low = 0.4, {}
    for n in (50, 100, 200):
        for s in (0, int(2 * n * np.log(n))):
            m = np.zeros(3)
            Q, worst = np.array([0.3, 1.0, 3.0]), np.inf
            for t in range(int(c * n * n)):
                m = m + (4 * Q / n * (1 - m / n) if t < s else 2 / n * np.maximum(1, 2 * Q * (1 - m / n)))
                worst = min(worst, np.diff(m).min() * n / (t + 1))
            low[n, s > 0] = worst
    assert min(low.values()) > 0.05 and low[200, True] > 0.7 * low[100, True]


def test_both_histories_sweep_the_same_interval():
    q1, c1 = 3.0, 0.05
    assert 4 * q1 * c1 < 1 - 1 / (2 * q1)
    Z = lambda t: 1 - np.exp(-4 * q1 * t)
    for tau in (0.01, 0.03, c1):
        s = np.linspace(0, tau, 2001)
        a = 1 - (1 - 2 * s) * np.exp(-4 * q1 * (tau - s))                # q0 -> q1
        b = Z(s) + 2 * (tau - s)                                         # q1 -> q0
        for z in (a, b):
            assert np.isclose(z.min(), 2 * tau) and np.isclose(z.max(), Z(tau)) and Z(tau) > 2 * tau
