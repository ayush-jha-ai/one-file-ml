"""Tests for advanced/02-logistic-regression. References: scikit-learn and PyTorch, float64.

Tolerances:
  - Newton's method vs scikit-learn (newton-cg, tol=1e-14):   1e-10 absolute
  - gradient descent vs Newton's method after 1000 steps:     1e-10 absolute
  - cost, gradient and Hessian vs PyTorch autograd:            1e-10 absolute
"""

import numpy as np
import pytest
import torch
from model import (
    cost_function,
    gradient_descent,
    gradient_function,
    hessian,
    newtons_method,
    predict_probability,
    sigmoid,
)
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression


@pytest.fixture
def data():
    x, y = make_classification(n_samples=300, n_features=4, n_informative=3, n_redundant=0,
                               flip_y=0.1, random_state=0)
    return x, y.astype(float)


def sklearn_reference(x, y, lambda_):
    # scikit-learn minimises 0.5 ||w||^2 + C sum(cost_i). Ours is
    # (1/m) [sum(cost_i) + lambda_/2 ||w||^2]. Multiply ours by m / lambda_ and the two
    # match when C = 1 / lambda_.
    kwargs = {"penalty": None} if lambda_ == 0 else {"C": 1 / lambda_}
    return LogisticRegression(solver="newton-cg", tol=1e-14, max_iter=10_000, **kwargs).fit(x, y)


@pytest.mark.parametrize("lambda_", [0.0, 3.0, 90.0])
def test_newton_matches_sklearn(data, lambda_):
    x, y = data
    ref = sklearn_reference(x, y, lambda_)
    w, b, _, _ = newtons_method(x, y, np.zeros(4), 0, 25, lambda_)
    np.testing.assert_allclose(w, ref.coef_[0], rtol=0, atol=1e-10)
    assert b == pytest.approx(ref.intercept_[0], abs=1e-10)
    np.testing.assert_allclose(predict_probability(x, w, b), ref.predict_proba(x)[:, 1],
                               atol=1e-10)


@pytest.mark.parametrize("lambda_", [0.0, 3.0])
def test_gradient_descent_matches_newton(data, lambda_):
    x, y = data
    w_nt, b_nt, _, _ = newtons_method(x, y, np.zeros(4), 0, 25, lambda_)
    w_gd, b_gd, _, _ = gradient_descent(x, y, np.zeros(4), 0, 1.0, 1000, lambda_)
    np.testing.assert_allclose(w_gd, w_nt, rtol=0, atol=1e-10)
    assert b_gd == pytest.approx(b_nt, abs=1e-10)


def test_cost_gradient_hessian_match_pytorch(data):
    x, y = data
    lambda_, m = 15.0, x.shape[0]
    rng = np.random.default_rng(1)
    w, b = rng.normal(size=x.shape[1]), -0.3

    def torch_cost(theta):
        z = torch.tensor(x) @ theta[:-1] + theta[-1]
        bce = torch.nn.functional.binary_cross_entropy_with_logits(z, torch.tensor(y))
        return bce + lambda_ / (2 * m) * theta[:-1] @ theta[:-1]

    theta = torch.tensor(np.append(w, b), requires_grad=True)
    cost = torch_cost(theta)
    cost.backward()
    H_ref = torch.autograd.functional.hessian(torch_cost, theta.detach()).numpy()

    dj_dw, dj_db = gradient_function(x, y, w, b, lambda_)
    assert cost_function(x, y, w, b, lambda_) == pytest.approx(cost.item(), abs=1e-10)
    np.testing.assert_allclose(np.append(dj_dw, dj_db), theta.grad.numpy(), rtol=0, atol=1e-10)
    np.testing.assert_allclose(hessian(x, w, b, lambda_), H_ref, rtol=0, atol=1e-10)


def test_sigmoid_is_stable_and_matches_pytorch():
    z = np.array([-1000.0, -40.0, -1.0, 0.0, 1.0, 40.0, 1000.0])
    with np.errstate(over="raise"):                # any overflow would raise here
        g = sigmoid(z)
    np.testing.assert_allclose(g, torch.sigmoid(torch.tensor(z)).numpy(), rtol=1e-12, atol=0)


def test_newton_converges_quadratically(data):
    x, y = data
    _, _, cost_history, _ = newtons_method(x, y, np.zeros(4), 0, 8, 0.0)
    gaps = np.array(cost_history[:-1]) - cost_history[-1]
    # Quadratic convergence: the gap roughly squares each step, so it is tiny by step 4.
    assert gaps[0] < 1e-1 and gaps[3] < 1e-10


def test_readme_examples_run(run_readme):
    assert run_readme(__file__) >= 4
