"""Testes de pmsp/de_probe.py (Entrada 297): a sonda nao usa f_opt, a bifurcacao reproduz a execucao continua, o modelo de classe e a decisao de Bayes."""
import numpy as np
import pandas as pd

from pmsp import de_host as DH
from pmsp import de_probe as PR

NP_, D_, T_ = 20, 5, 40


def sphere(x):
    return np.sum(np.asarray(x) ** 2, axis=1)


def test_features_do_not_depend_on_f_opt_translation_or_positive_scale():
    a = PR.probe_and_fork(0, 0, 11, (20,), T=T_, problem=(sphere, 0.0), NP=NP_, D=D_)[0]
    b = PR.probe_and_fork(0, 0, 11, (20,), T=T_, problem=(lambda x: 5.0 * sphere(x) + 100.0, 100.0), NP=NP_, D=D_)[0]
    for k in PR.FEATS_MIX:
        assert abs(a[k] - b[k]) < 1e-9, k                                                   # the selection of DE depends only on the ordering of f
    assert abs((b["lg2"] - a["lg2"]) - np.log10(5.0)) < 1e-9 or a["lg2"] == b["lg2"] == np.log10(DH.FLOOR)   # the final error scales by 5 (unless both sit on the floor)


def _manual(seed, K, B, T, probe_gens):
    """Reimplementa a sonda e uma continuacao SEM bifurcar: o gerador segue o mesmo fluxo."""
    f, fopt = sphere, 0.0
    rng = np.random.default_rng(seed)
    pop = rng.uniform(DH.LOW, DH.HIGH, size=(NP_, D_))
    fit = np.asarray(f(pop), dtype=float)
    srng = np.random.default_rng(seed + 31_337)
    perm = None
    for t in range(K):
        if t % 5 == 0:
            perm = srng.permutation(5)
        DH.generation(pop, fit, int(perm[t % 5]), rng, f)
    for _ in range(T - K):
        DH.generation(pop, fit, B, rng, f)
    return float(np.log10(max(float(fit.min()) - fopt, DH.FLOOR)))


def test_fork_equals_a_direct_continuous_run_at_every_probe_length():
    rows = PR.probe_and_fork(0, 0, 5, (10, 20), T=T_, problem=(sphere, 0.0), NP=NP_, D=D_)
    for r in rows:
        for B in range(5):
            assert abs(r[f"lg{B}"] - _manual(5, r["K"], B, T_, None)) < 1e-12, (r["K"], B)


def test_fixed_probe_uses_the_given_arm_and_one_success_feature():
    r = PR.probe_and_fork(0, 0, 3, (15,), T=T_, probe="fixed", arm=1, problem=(sphere, 0.0), NP=NP_, D=D_)[0]
    assert set(PR.FEATS_FIX) <= set(r) and "s0" not in r


def test_lda_separates_classes_and_posterior_is_a_distribution():
    rng = np.random.default_rng(0)
    means = np.array([[0.0, 0.0, 0.0], [6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 6.0]])      # six standard deviations apart: the Bayes error is about 0.1%
    X = np.vstack([m + rng.standard_normal((15, 3)) for m in means])
    y = np.repeat(np.arange(4), 15)
    Xt = np.vstack([m + rng.standard_normal((30, 3)) for m in means])
    yt = np.repeat(np.arange(4), 30)
    lda = PR.LDA(0.1).fit(X, y)
    P = lda.post(Xt)
    assert np.allclose(P.sum(1), 1.0) and (P >= 0).all()
    assert (lda.cl[P.argmax(1)] == yt).mean() > 0.97


def test_bayes_decision_minimises_expected_log_error_and_differs_from_map():
    G = np.array([[0.0, 5.0, 5.0, 5.0, 5.0],
                  [5.0, 0.0, 5.0, 5.0, 5.0],
                  [5.0, 0.0, 5.0, 5.0, 5.0]])
    P = np.array([[0.4, 0.3, 0.3], [1.0, 0.0, 0.0], [0.0, 0.5, 0.5]])
    assert list(PR.decide_bayes(P, G)) == [1, 0, 1]                                         # expected values: (3, 2.0...) -> continuation 1 for the first row
    assert list(PR.decide_map(P, G)) == [0, 0, 1]                                           # the most probable class has its own best continuation


def test_class_table_is_the_mean_per_class_and_continuation():
    df = pd.DataFrame(dict(fun=[1, 1, 2, 2], **{f"lg{B}": [float(B), float(B) + 2.0, 10.0 + B, 12.0 + B] for B in range(5)}))
    G = PR.class_table(df, [1, 2])
    assert G.shape == (2, 5) and abs(G[0, 3] - 4.0) < 1e-12 and abs(G[1, 0] - 11.0) < 1e-12
