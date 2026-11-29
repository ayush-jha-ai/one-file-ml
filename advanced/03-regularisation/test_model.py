"""Tests for advanced/03-regularisation. Reference: scikit-learn Ridge and Lasso, float64.

Tolerances:
  - ridge vs scikit-learn Ridge(alpha = m * lambda_):        1e-10 absolute
  - lasso vs scikit-learn Lasso(alpha = lambda_, tol=1e-14):  1e-8 absolute
  - lasso optimality (subgradient) conditions:               1e-9 absolute
"""

import numpy as np
import pytest
from model import (
    centre_data,
    cost_function,
    lasso,
    lasso_lambda_max,
    regularisation_path,
    ridge,
    soft_threshold,
)
from sklearn.datasets import load_diabetes
from sklearn.linear_model import Lasso, Ridge


@pytest.fixture
def data():
    x, y = load_diabetes(return_X_y=True)
    return x, y


@pytest.mark.parametrize("lambda_", [1e-3, 0.1, 1.0, 10.0])
def test_ridge_matches_sklearn(data, lambda_):
    x, y = data
    ref = Ridge(alpha=len(y) * lambda_).fit(x, y)
    w, b = ridge(x, y, lambda_)
    np.testing.assert_allclose(w, ref.coef_, rtol=0, atol=1e-10)
    assert b == pytest.approx(ref.intercept_, abs=1e-10)


@pytest.mark.parametrize("lambda_", [0.01, 0.1, 0.5, 1.0])
def test_lasso_matches_sklearn(data, lambda_):
    x, y = data
    ref = Lasso(alpha=lambda_, tol=1e-14, max_iter=1_000_000).fit(x, y)
    w, b = lasso(x, y, lambda_)
    np.testing.assert_allclose(w, ref.coef_, rtol=0, atol=1e-8)
    assert b == pytest.approx(ref.intercept_, abs=1e-8)
    np.testing.assert_array_equal(w != 0, ref.coef_ != 0)   # identical selected features


@pytest.mark.parametrize("lambda_", [0.05, 0.3])
def test_lasso_satisfies_optimality_conditions(data, lambda_):
    # At the lasso minimum, with c_j = x_j . r / m (r = centred residual):
    #   w_j != 0  =>  c_j = lambda_ * sign(w_j)        w_j == 0  =>  |c_j| <= lambda_
    x, y = data
    w, b = lasso(x, y, lambda_)
    xc, yc, _, _ = centre_data(x, y)
    c = xc.T @ (yc - xc @ w) / len(y)
    active = w != 0
    np.testing.assert_allclose(c[active], lambda_ * np.sign(w[active]), rtol=0, atol=1e-9)
    assert np.all(np.abs(c[~active]) <= lambda_ + 1e-9)


def test_lasso_cost_not_beaten_by_sklearn(data):
    x, y = data
    ref = Lasso(alpha=0.2, tol=1e-14, max_iter=1_000_000).fit(x, y)
    w, b = lasso(x, y, 0.2)
    ours = cost_function(x, y, w, b, 0.2, "l1")
    theirs = cost_function(x, y, ref.coef_, ref.intercept_, 0.2, "l1")
    assert ours <= theirs + 1e-12


def test_lambda_max_is_exact(data):
    x, y = data
    top = lasso_lambda_max(x, y)
    assert np.count_nonzero(lasso(x, y, top)[0]) == 0
    assert np.count_nonzero(lasso(x, y, 0.999 * top)[0]) == 1


def test_soft_threshold():
    rho = np.array([-3.0, -1.0, -0.5, 0.0, 0.5, 1.0, 3.0])
    np.testing.assert_array_equal(soft_threshold(rho, 1.0), [-2, 0, 0, 0, 0, 0, 2])


def test_ridge_never_zeroes_lasso_does(data):
    x, y = data
    lambdas = np.geomspace(1e-3, 1.0, 12)
    assert np.all(regularisation_path(x, y, lambdas, "l2") != 0)
    assert np.count_nonzero(regularisation_path(x, y, lambdas, "l1")[-1]) < x.shape[1]


def test_readme_examples_run(run_readme):
    assert run_readme(__file__) >= 4
