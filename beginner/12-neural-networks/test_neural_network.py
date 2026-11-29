"""Checks for lesson 12."""

import numpy as np
import torch
from neural_network import cost_function, forward, gradient_descent, gradient_function

x_train = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
y_train = np.array([0, 1, 1, 0])


def test_learns_xor():
    rng = np.random.default_rng(1)
    W1, b1, W2, b2, cost_history = gradient_descent(x_train, y_train, rng.normal(0, 1, (2, 3)),
                                                    np.zeros(3), rng.normal(0, 1, 3), 0, 1.0,
                                                    10000)
    answers = [forward(x, W1, b1, W2, b2)[1] for x in x_train]
    assert np.all(np.round(answers) == y_train) and cost_history[-1] < 0.01


def test_gradients_match_pytorch():
    rng = np.random.default_rng(5)
    W1, b1, W2, b2 = rng.normal(size=(2, 3)), rng.normal(size=3), rng.normal(size=3), 0.4
    ours = gradient_function(x_train, y_train, W1, b1, W2, b2)
    t = [torch.tensor(v, dtype=torch.float64, requires_grad=True) for v in (W1, b1, W2, b2)]
    hidden = torch.sigmoid(torch.tensor(x_train) @ t[0] + t[1])
    out = torch.sigmoid(hidden @ t[2] + t[3])
    y = torch.tensor(y_train, dtype=torch.float64)
    loss = torch.mean(-y * torch.log(out) - (1 - y) * torch.log(1 - out))
    loss.backward()
    assert abs(cost_function(x_train, y_train, W1, b1, W2, b2) - loss.item()) < 1e-12
    for g, tensor in zip(ours, t, strict=True):
        np.testing.assert_allclose(g, tensor.grad.numpy(), atol=1e-12)


def test_readme(check_lesson_readme):
    assert check_lesson_readme(__file__, "neural_network.py") >= 6
