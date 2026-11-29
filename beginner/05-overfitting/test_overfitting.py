"""Checks for lesson 05."""

import numpy as np
from overfitting import cost_function, gradient_descent, gradient_function, make_polynomial_features
from sklearn.linear_model import Ridge

x_train = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])
y_train = np.array([0.2, -0.6, 0.4, 0.0, 1.3])
x_test = np.array([-0.75, -0.25, 0.25, 0.75])
y_test = np.array([-0.25, 0.05, 0.35, 0.65])


def test_matches_sklearn_ridge():
    # Ridge minimises sum(errors^2) + alpha * sum(w^2); ours is that divided by 2m with
    # alpha = lambda_, so the answers are the same.
    x_poly = make_polynomial_features(x_train, 4)
    for lambda_ in (0.1, 1.0):
        reference = Ridge(alpha=lambda_).fit(x_poly, y_train)
        w, b, _, _ = gradient_descent(x_poly, y_train, np.zeros(4), 0, 5.0e-1, 10000, lambda_)
        np.testing.assert_allclose(w, reference.coef_, atol=1e-6)
        assert abs(b - reference.intercept_) < 1e-6


def test_penalty_helps_on_new_days():
    x_poly = make_polynomial_features(x_train, 4)
    x_test_poly = make_polynomial_features(x_test, 4)
    w0, b0, _, _ = gradient_descent(x_poly, y_train, np.zeros(4), 0, 5.0e-1, 10000, 0.0)
    w1, b1, _, _ = gradient_descent(x_poly, y_train, np.zeros(4), 0, 5.0e-1, 10000, 0.1)
    assert cost_function(x_poly, y_train, w0, b0, 0) < 1e-6
    assert cost_function(x_test_poly, y_test, w1, b1, 0) < cost_function(x_test_poly, y_test,
                                                                         w0, b0, 0) / 5


def test_gradient_matches_numpy():
    x_poly = make_polynomial_features(x_train, 4)
    w, b, lambda_ = np.array([0.3, -1.0, 0.5, 2.0]), 0.1, 0.7
    error = x_poly @ w + b - y_train
    dj_dw, dj_db = gradient_function(x_poly, y_train, w, b, lambda_)
    np.testing.assert_allclose(dj_dw, x_poly.T @ error / 5 + lambda_ / 5 * w)
    assert abs(dj_db - error.mean()) < 1e-12


def test_readme(check_lesson_readme):
    assert check_lesson_readme(__file__, "overfitting.py") >= 6
