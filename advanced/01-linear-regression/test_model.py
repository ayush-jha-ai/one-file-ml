"""Tests for advanced/01-linear-regression. References: scikit-learn and PyTorch, float64.

Tolerances:
  - closed form vs scikit-learn:        1e-10 absolute (both are exact solvers)
  - gradient descent vs scikit-learn:   1e-8 absolute after 2000 steps
  - cost and gradient vs PyTorch:       1e-10 absolute
"""

import numpy as np
import pytest
import torch
from model import (
    cost_function,
    gradient_descent,
    gradient_function,
    max_stable_learning_rate,
    normal_equation,
)
from sklearn.datasets import make_regression
from sklearn.linear_model import LinearRegression


@pytest.fixture
def data():
    x, y = make_regression(n_samples=200, n_features=5, noise=10.0, random_state=0)
    return x, y


def test_normal_equation_matches_sklearn(data):
    x, y = data
    ref = LinearRegression().fit(x, y)
    w, b = normal_equation(x, y)
    np.testing.assert_allclose(w, ref.coef_, rtol=0, atol=1e-10)
    assert b == pytest.approx(ref.intercept_, abs=1e-10)


def test_gradient_descent_matches_sklearn(data):
    x, y = data
    ref = LinearRegression().fit(x, y)
    alpha = 0.5 * max_stable_learning_rate(x)
    w, b, _, _ = gradient_descent(x, y, np.zeros(5), 0, alpha, 2000)
    np.testing.assert_allclose(w, ref.coef_, rtol=0, atol=1e-8)
    assert b == pytest.approx(ref.intercept_, abs=1e-8)


def test_cost_and_gradient_match_pytorch(data):
    x, y = data
    rng = np.random.default_rng(1)
    w, b = rng.normal(size=x.shape[1]), 0.7

    w_t = torch.tensor(w, requires_grad=True)
    b_t = torch.tensor(b, dtype=torch.float64, requires_grad=True)
    cost = torch.mean((torch.tensor(x) @ w_t + b_t - torch.tensor(y)) ** 2) / 2
    cost.backward()

    dj_dw, dj_db = gradient_function(x, y, w, b)
    assert cost_function(x, y, w, b) == pytest.approx(cost.item(), abs=1e-10)
    np.testing.assert_allclose(dj_dw, w_t.grad.numpy(), rtol=0, atol=1e-10)
    assert dj_db == pytest.approx(b_t.grad.item(), abs=1e-10)


def test_cost_never_increases_below_half_the_limit(data):
    x, y = data
    alpha = 0.5 * max_stable_learning_rate(x)
    _, _, cost_history, _ = gradient_descent(x, y, np.zeros(5), 0, alpha, 500)
    assert np.all(np.diff(cost_history) <= 1e-9)


@pytest.mark.parametrize("factor, converges", [(0.99, True), (1.01, False)])
def test_learning_rate_limit_is_exact(data, factor, converges):
    x, y = data
    alpha = factor * max_stable_learning_rate(x)
    _, _, cost_history, _ = gradient_descent(x, y, np.zeros(5), 0, alpha, 3000)
    w_best, b_best = normal_equation(x, y)
    best_cost = cost_function(x, y, w_best, b_best)
    if converges:
        assert cost_history[-1] == pytest.approx(best_cost, rel=1e-8)
    else:
        assert cost_history[-1] > 1e6 * cost_history[0]


def test_duplicated_feature_gives_the_minimum_norm_answer():
    # Column 2 is an exact copy of column 1, so infinitely many (w1, w2) fit equally well.
    rng = np.random.default_rng(0)
    x1 = rng.normal(size=100)
    x = np.column_stack([x1, x1])
    y = 3 * x1 + rng.normal(scale=0.1, size=100)
    ref = LinearRegression().fit(x, y)  # scikit-learn returns the minimum-norm solution
    w, _, _, _ = gradient_descent(x, y, np.zeros(2), 0, 0.2, 2000)
    np.testing.assert_allclose(w, ref.coef_, rtol=0, atol=1e-8)
    assert w[0] == pytest.approx(w[1], abs=1e-12)


def test_readme_examples_run(run_readme):
    assert run_readme(__file__) >= 4
