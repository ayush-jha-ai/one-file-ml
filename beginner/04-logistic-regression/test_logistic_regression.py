"""Checks for lesson 04."""

import numpy as np
import pytest
from logistic_regression import cost_function, gradient_descent, gradient_function, sigmoid
from sklearn.linear_model import LogisticRegression

x_train = np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
y_train = np.array([0, 0, 1, 0, 1, 1])


def test_matches_sklearn():
    reference = LogisticRegression(penalty=None, tol=1e-12, max_iter=10000).fit(x_train[:, None],
                                                                              y_train)
    w, b, _, _ = gradient_descent(x_train, y_train, 0, 0, 1.0e-1, 10000)
    assert w == pytest.approx(reference.coef_[0, 0], abs=1e-4)
    assert b == pytest.approx(reference.intercept_[0], abs=1e-4)


def test_cost_and_gradient_match_numpy():
    w, b = 1.3, -0.7
    p = 1 / (1 + np.exp(-(w * x_train + b)))
    expected = -np.mean(y_train * np.log(p) + (1 - y_train) * np.log(1 - p))
    assert cost_function(x_train, y_train, w, b) == pytest.approx(expected)
    dj_dw, dj_db = gradient_function(x_train, y_train, w, b)
    assert dj_dw == pytest.approx(np.mean((p - y_train) * x_train))
    assert dj_db == pytest.approx(np.mean(p - y_train))
    assert sigmoid(0) == 0.5


def test_readme(check_lesson_readme):
    assert check_lesson_readme(__file__, "logistic_regression.py") >= 6
