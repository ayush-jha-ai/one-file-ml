"""Checks for lesson 01. Kept separate from the lesson so the lesson stays easy to read."""

import numpy as np
import pytest
from linear_regression import cost_function, gradient_descent, gradient_function
from sklearn.linear_model import LinearRegression

x_train = np.array([1.0, 2.0, 3.0])
y_train = np.array([300.0, 500.0, 700.0])


def test_finds_w_200_b_100():
    w, b, cost_history, parameters_history = gradient_descent(x_train, y_train, 0, 0, 1.0e-2, 10000)
    assert w == pytest.approx(200, abs=1e-3)
    assert b == pytest.approx(100, abs=1e-3)
    assert len(cost_history) == len(parameters_history) == 10000


def test_matches_sklearn_on_noisy_data():
    x = np.array([1.0, 2.0, 3.0, 4.0])
    y = np.array([300.0, 500.0, 700.0, 800.0])
    reference = LinearRegression().fit(x[:, None], y)
    w, b, _, _ = gradient_descent(x, y, 0, 0, 1.0e-2, 10000)
    assert w == pytest.approx(reference.coef_[0], abs=1e-4)
    assert b == pytest.approx(reference.intercept_, abs=1e-4)


def test_cost_and_gradient_match_numpy():
    # The same formulas written with whole arrays at once
    w, b = 37.0, -12.0
    error = w * x_train + b - y_train
    assert cost_function(x_train, y_train, w, b) == pytest.approx(np.mean(error**2) / 2)
    dj_dw, dj_db = gradient_function(x_train, y_train, w, b)
    assert dj_dw == pytest.approx(np.mean(error * x_train))
    assert dj_db == pytest.approx(np.mean(error))


def test_cost_never_goes_up():
    _, _, cost_history, _ = gradient_descent(x_train, y_train, 0, 0, 1.0e-2, 2000)
    assert np.all(np.diff(cost_history) <= 0)


def test_readme(check_lesson_readme):
    assert check_lesson_readme(__file__, "linear_regression.py") >= 10
