import numpy as np
import pytest

from memoperio.survey import bh, coef_summary, logit, weighted_prevalence


def _data(n=4000, seed=1):
    rng = np.random.default_rng(seed)
    x = rng.integers(0, 2, n).astype(float)
    z = rng.standard_normal(n)
    p = 1 / (1 + np.exp(-(-1 + 0.7 * x + 0.5 * z)))
    y = (rng.random(n) < p).astype(float)
    return x, z, y


def test_logit_recovers_coefficients():
    x, z, y = _data(20000)
    fit = logit(np.column_stack([np.ones(len(y)), x, z]), y)
    assert fit.ok
    assert fit.beta[1] == pytest.approx(0.7, abs=0.08)
    assert fit.beta[2] == pytest.approx(0.5, abs=0.06)


def test_unweighted_matches_statsmodels_style_mle():
    # Newton MLE: score is zero at the solution
    x, z, y = _data()
    X = np.column_stack([np.ones(len(y)), x, z])
    fit = logit(X, y)
    p = 1 / (1 + np.exp(-X @ fit.beta))
    assert np.allclose(X.T @ (y - p), 0, atol=1e-6)


def test_sandwich_close_to_model_based_without_design():
    x, z, y = _data(20000)
    X = np.column_stack([np.ones(len(y)), x, z])
    fit = logit(X, y)
    p = 1 / (1 + np.exp(-X @ fit.beta))
    model_cov = np.linalg.inv((X * (p * (1 - p))[:, None]).T @ X)
    assert np.sqrt(fit.cov[1, 1]) == pytest.approx(np.sqrt(model_cov[1, 1]), rel=0.05)


def test_design_df_and_ci():
    x, z, y = _data(2000)
    psu = np.tile([1, 2], 1000)
    strata = np.repeat(np.arange(10), 200)
    fit = logit(np.column_stack([np.ones(len(y)), x]), y, None, psu, strata)
    assert fit.df == 20 - 10
    s = coef_summary(fit)
    assert s["lo"] < s["or"] < s["hi"]


def test_weights_scale_invariant():
    x, z, y = _data(3000)
    X = np.column_stack([np.ones(len(y)), x])
    w = np.random.default_rng(0).uniform(0.5, 3, len(y))
    a, b = logit(X, y, w), logit(X, y, 1000 * w)
    assert np.allclose(a.beta, b.beta) and np.allclose(a.cov, b.cov)


def test_degenerate_fits_flagged():
    y = np.zeros(50)
    fit = logit(np.column_stack([np.ones(50), np.r_[np.zeros(25), np.ones(25)]]), y)
    assert not fit.ok and "single" in fit.note
    assert np.isnan(coef_summary(fit)["or"])
    # complete separation
    x = np.r_[np.zeros(30), np.ones(30)]
    sep = logit(np.column_stack([np.ones(60), x]), x.copy())
    assert not sep.ok


def test_input_validation():
    with pytest.raises(ValueError):
        logit(np.ones((5, 2)), np.array([0, 1, 2, 0, 1.0]))
    with pytest.raises(ValueError):
        logit(np.ones((5, 2)), np.ones(5), strata=np.ones(5))
    with pytest.raises(ValueError):
        logit(np.ones(5), np.ones(5))


def test_bh_known_values():
    p = np.array([0.01, 0.04, 0.03, 0.005, np.nan])
    q = bh(p)
    assert np.isnan(q[-1])
    assert q[3] == pytest.approx(0.02)
    assert q[0] == pytest.approx(0.02)
    assert q[2] == pytest.approx(0.04) and q[1] == pytest.approx(0.04)
    assert np.isnan(bh([np.nan])).all()


def test_weighted_prevalence():
    assert weighted_prevalence([1, 0, np.nan], [3, 1, 5]) == pytest.approx(75)


def test_separated_indicators():
    from memoperio.survey import separated_indicators
    y = np.array([0, 0, 1, 1, 0, 1.0])
    cov = np.column_stack([[1, 0, 0, 0, 0, 0], [0, 1, 1, 0, 1, 0], [1, 1, 1, 1, 1, 1], [0.3, 1.2, 2, 3, 4, 5]])
    assert separated_indicators(cov, y) == [0, 2]
