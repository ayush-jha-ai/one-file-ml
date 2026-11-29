"""Checks for lesson 02. Kept separate from the lesson so the lesson stays easy to read."""

import numpy as np
import pytest
from multiple_features import cost_function, gradient_descent, gradient_function, predict
from sklearn.linear_model import LinearRegression

x_train = np.array([[1.0, 2.0], [2.0, 3.0], [3.0, 3.0], [1.5, 1.0]])
y_train = np.array([300.0, 500.0, 650.0, 325.0])


def test_finds_the_true_weights():
    w, b, _, _ = gradient_descent(x_train, y_train, np.zeros(2), 0, 5.0e-2, 10000)
    np.testing.assert_allclose(w, [150, 50], atol=1e-6)
    assert b == pytest.approx(50, abs=1e-6)


def test_matches_sklearn():
    y = y_train + np.array([10.0, -5.0, 3.0, -8.0])
    reference = LinearRegression().fit(x_train, y)
    w, b, _, _ = gradient_descent(x_train, y, np.zeros(2), 0, 5.0e-2, 20000)
    np.testing.assert_allclose(w, reference.coef_, atol=1e-6)
    assert b == pytest.approx(reference.intercept_, abs=1e-6)


def test_cost_and_gradient_match_numpy():
    w, b = np.array([30.0, -7.0]), 4.0
    error = x_train @ w + b - y_train
    assert predict(x_train[2], w, b) == pytest.approx(x_train[2] @ w + b)
    assert cost_function(x_train, y_train, w, b) == pytest.approx(np.mean(error**2) / 2)
    dj_dw, dj_db = gradient_function(x_train, y_train, w, b)
    np.testing.assert_allclose(dj_dw, x_train.T @ error / 4)
    assert dj_db == pytest.approx(np.mean(error))


def test_readme(check_lesson_readme):
    assert check_lesson_readme(__file__, "multiple_features.py") >= 8
