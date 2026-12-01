"""Estimators must recover a truth known in closed form, not just agree with each other."""
import numpy as np
import pytest
from scipy.optimize import check_grad

from mortgage_cr import likelihood as lk
from mortgage_cr.cif import cif
from mortgage_cr.ipcw import ipcw_weights
from mortgage_cr.simulate import person_period, simulate


# --- CIF -----------------------------------------------------------------------------------------

def test_cif_matches_closed_form_for_constant_hazards():
    h1, h2, H = 0.004, 0.03, 36
    c1, c2, s = cif(np.full((1, H), h1), np.full((1, H), h2))
    q = 1 - h1 - h2
    assert c1[0, -1] == pytest.approx(h1 * (1 - q ** H) / (h1 + h2), rel=1e-12)
    assert c2[0, -1] == pytest.approx(h2 * (1 - q ** H) / (h1 + h2), rel=1e-12)
    np.testing.assert_allclose(c1 + c2 + s, 1.0, atol=1e-12)


def test_cif_rejects_invalid_hazards():
    with pytest.raises(ValueError):
        cif(np.array([[0.6]]), np.array([[0.5]]))
    with pytest.raises(ValueError):
        cif(np.array([[-0.1]]), np.array([[0.1]]))


# --- IPCW ----------------------------------------------------------------------------------------

def test_ipcw_is_one_without_censoring():
    k = np.array([0, 3, 5, 12, 12])
    event = np.array([1, 2, 1, 0, 0])
    np.testing.assert_array_equal(ipcw_weights(k, event, 12, np.ones(5)), 1.0)


def test_ipcw_small_example_by_hand():
    # month 0: 4 at risk, 1 censored -> G(1) = 3/4; month 1: 3 at risk, 1 censored -> G(2) = 3/4 * 2/3 = 1/2
    k = np.array([0, 1, 1, 2])
    event = np.array([0, 0, 1, 0])
    np.testing.assert_allclose(ipcw_weights(k, event, 2, np.ones(4)), [0, 0, 4 / 3, 2])


def test_ipcw_weighted_label_recovers_true_cif():
    h1, h2, H = 0.01, 0.04, 12
    _, k, event, t1, t2 = simulate(200_000, H, [0.0], [0.0], np.full(H, np.log(h1 / (1 - h1 - h2))),
                                   np.full(H, np.log(h2 / (1 - h1 - h2))), censor_rate=0.03, seed=3)
    truth = cif(t1[:1], t2[:1])[0][0, -1]
    w = ipcw_weights(k, event, H, np.ones(len(k)))
    est = (w * ((event == 1) & (k < H))).sum() / w.sum()
    naive = ((event == 1) & (k < H)).mean()
    assert est == pytest.approx(truth, abs=0.002)
    assert abs(naive - truth) > 0.005                 # ignoring censoring is visibly biased


# --- likelihood ----------------------------------------------------------------------------------

@pytest.mark.parametrize("kind", ["hazard", "hazard_cloglog", "logistic"])
def test_gradient_matches_finite_differences(kind):
    rng = np.random.default_rng(0)
    n, p = 200, 4
    X = np.hstack([np.ones((n, 1)), rng.normal(size=(n, p - 1))])
    y = rng.integers(0, 2 if kind == "logistic" else 3, size=n)
    s = rng.uniform(0.5, 2.0, size=n)
    beta = rng.normal(scale=0.3, size=p * lk.N_ETA[kind])
    f = lambda b: lk._objective(b, X, y, s, 2.0, 1, kind)[0]
    g = lambda b: lk._objective(b, X, y, s, 2.0, 1, kind)[1]
    assert check_grad(f, g, beta) < 1e-6


def test_logistic_matches_sklearn():
    sklearn = pytest.importorskip("sklearn.linear_model")
    rng = np.random.default_rng(1)
    n = 2000
    X = rng.normal(size=(n, 3))
    y = (rng.random(n) < 1 / (1 + np.exp(-(X @ [1.0, -0.5, 0.2] - 1)))).astype(int)
    w = rng.uniform(0.5, 1.5, size=n)
    w *= n / w.sum()                                   # our objective normalises weights to mean 1
    ours = lk.fit(np.hstack([np.ones((n, 1)), X]), y, w, 0.7, "logistic", n_base=1)["beta"][:, 0]
    ref = sklearn.LogisticRegression(C=0.7, tol=1e-10, max_iter=10_000).fit(X, y, sample_weight=w)
    np.testing.assert_allclose(ours, np.r_[ref.intercept_, ref.coef_[0]], atol=1e-5)


def test_hazard_model_recovers_parameters_and_cif():
    H = 6
    b1, b2 = np.array([0.7, -0.4]), np.array([-0.2, 0.5])
    base1, base2 = np.linspace(-4.5, -4.0, H), np.full(H, -3.0)
    X, k, event, h1, h2 = simulate(80_000, H, b1, b2, base1, base2, censor_rate=0.02, seed=7)
    design, y, _ = person_period(X, k, event, H)
    model = lk.fit(design, y, np.ones(len(y)), 1e6, "hazard", n_base=H)
    np.testing.assert_allclose(model["beta"][H:, 0], b1, atol=0.05)
    np.testing.assert_allclose(model["beta"][H:, 1], b2, atol=0.03)
    n = len(X)
    p = lk.predict(model, np.hstack([np.tile(np.eye(H), (n, 1)), np.repeat(X, H, axis=0)]))
    est = cif(p[:, 1].reshape(n, H), p[:, 2].reshape(n, H))[0][:, -1]
    truth = cif(h1, h2)[0][:, -1]
    assert np.abs(est - truth).mean() < 0.003


def test_person_period_rows():
    X = np.zeros((3, 1))
    design, y, idx = person_period(X, k=np.array([2, 1, 4]), event=np.array([1, 0, 0]), H=4)
    # default at k = 2: months 0-2; censored at k = 1: months 0-1; no event within H = 4: months 0-3
    np.testing.assert_array_equal(idx, [0, 0, 0, 1, 1, 2, 2, 2, 2])
    np.testing.assert_array_equal(y, [0, 0, 1, 0, 0, 0, 0, 0, 0])
    np.testing.assert_array_equal(design[:, :4].argmax(axis=1), [0, 1, 2, 0, 1, 0, 1, 2, 3])


def test_fit_refuses_missing_class():
    with pytest.raises(ValueError):
        lk.fit(np.ones((3, 1)), np.array([0, 1, 1]), np.ones(3), 1.0, "hazard", n_base=1)
