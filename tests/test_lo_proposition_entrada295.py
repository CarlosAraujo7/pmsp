"""Proposicao (Entrada 295): no laboratorio LeadingOnes com q conhecido, a politica miope (RLS_2 se P2(i) > P1(i), senao RLS_1) maximiza o nivel esperado em T para QUALQUER horizonte e QUALQUER politica (aleatorizada, com memoria).
Prova por acoplamento: os saltos G_1, G_2, ... sao independentes do operador e do tempo, logo o nivel apos m melhoras, l_m, nao depende da politica; o desempenho e' l_{M_T}; o tempo de espera no estado m tem, por iteracao, probabilidade
de sucesso <= p*(l_m) = max_k P_k(l_m); com os MESMOS sorteios U_{m,s} por contagem m, o sucesso de qualquer politica na tentativa s implica o da miope, entao W_m^miope <= W_m^pi ponto a ponto, M_T^miope >= M_T^pi e l_{M_T} e' nao decrescente em M_T.
Estes testes implementam o acoplamento e conferem a dominancia ponto a ponto, e comparam o valor exato da miope com milhares de politicas markovianas aleatorias."""
import numpy as np

from pmsp import lo_exact as E


def level_sequence(n, i0, rng):
    """l_0 = i0 e l_m = min(n, l_{m-1} + 1 + G_m), G geometrico (P(G >= g) = 2^-g)."""
    ls = [i0]
    while ls[-1] < n:
        u = rng.random()
        g = int(np.floor(-np.log2(max(u, 1e-300))))
        ls.append(min(n, ls[-1] + 1 + g))
    return ls


def run_coupled(n, T, P1, P2, qm, ls, U, policy):
    """Executa uma politica sobre a MESMA sequencia de niveis ls e os mesmos sorteios U[m, s]. policy(m, s, hist) -> braco (hist = lista de (braco, sucesso) na contagem atual)."""
    t, m = 0, 0
    while t < T and m < len(ls) - 1:
        level = ls[m]
        hist = []
        s = 0
        while t < T:
            a = policy(m, s, hist)
            p = P1[level] if a == 0 else min(1.0, qm * P2[level])
            y = U[m, s] < p
            hist.append((a, y))
            t += 1
            s += 1
            if y:
                m += 1
                break
    return m, ls[m]


def test_pathwise_dominance_of_the_myopic_policy_over_arbitrary_history_dependent_policies():
    n, T, nrep = 24, 160, 400
    Pimp, _ = E.tables(n, [1, 2])
    P1, P2 = Pimp[0], Pimp[1]
    rng = np.random.default_rng(11)
    for qm in (0.3, 1.0, 3.0):
        myopic = lambda m, s, hist, qm=qm: 1 if min(1.0, qm * P2[LEV[0][m]]) > P1[LEV[0][m]] else 0
        pol_rng = np.random.default_rng(5)
        policies = [
            lambda m, s, hist: int(pol_rng.integers(0, 2)),                                      # randomizada
            lambda m, s, hist: 1,                                                                # sempre RLS_2
            lambda m, s, hist: 0,                                                                # sempre RLS_1
            lambda m, s, hist: s % 2,                                                            # alterna
            lambda m, s, hist: 1 - (1 if min(1.0, qm * P2[LEV[0][m]]) > P1[LEV[0][m]] else 0),    # anti-miope
            lambda m, s, hist: (sum(1 for a, y in hist if not y) // 3) % 2,                       # depende da historia dentro da contagem
            lambda m, s, hist: 1 if (m % 3 == 0) else 0,                                          # depende da contagem
        ]
        for _ in range(nrep):
            i0 = min(n, int(np.floor(-np.log2(max(rng.random(), 1e-300)))))
            ls = level_sequence(n, i0, rng)
            LEV = [ls]                                                                           # fecha sobre a sequencia desta repeticao
            U = rng.random((len(ls), T + 1))
            mm, lm = run_coupled(n, T, P1, P2, qm, ls, U, myopic)
            for pol in policies:
                mp, lp = run_coupled(n, T, P1, P2, qm, ls, U, pol)
                assert mm >= mp and lm >= lp, "o acoplamento da prova falhou"


def test_coupled_myopic_matches_the_exact_value_of_the_myopic_policy():
    n, T, nrep, qm = 24, 160, 6000, 1.0
    Pimp, _ = E.tables(n, [1, 2])
    P1, P2 = Pimp[0], Pimp[1]
    rng = np.random.default_rng(3)
    levels = []
    for _ in range(nrep):
        i0 = min(n, int(np.floor(-np.log2(max(rng.random(), 1e-300)))))
        ls = level_sequence(n, i0, rng)
        U = rng.random((len(ls), T + 1))
        myopic = lambda m, s, hist: 1 if min(1.0, qm * P2[ls[m]]) > P1[ls[m]] else 0
        levels.append(100.0 * run_coupled(n, T, P1, P2, qm, ls, U, myopic)[1] / n)
    exact = E.value(n, E.forward(n, T, Pimp, E.pol_dynamic(2, n, Pimp)))
    se = np.std(levels, ddof=1) / np.sqrt(nrep)
    assert abs(np.mean(levels) - exact) < 4 * se + 1e-9


def test_exact_myopic_value_dominates_thousands_of_random_markov_policies():
    n, T = 20, 120
    Pimp, _ = E.tables(n, [1, 2])
    best = E.value(n, E.forward(n, T, Pimp, E.pol_dynamic(2, n, Pimp)))
    rng = np.random.default_rng(1)
    worst_gap = 1e9
    for _ in range(1500):
        W = rng.random((T, 1, n + 1)) ** rng.choice([0.2, 1.0, 5.0])                              # probabilidade de escolher o RLS_2 por (t, nivel), aleatoria
        def policy(t, W=W):
            q = np.vstack([1.0 - W[t, 0], W[t, 0]])
            return q
        v = E.value(n, E.forward(n, T, Pimp, policy))
        worst_gap = min(worst_gap, best - v)
    assert worst_gap >= -1e-9                                                                      # nenhuma politica markoviana aleatoria supera a miope
