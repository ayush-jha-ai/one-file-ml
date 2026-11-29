"""Checks for lesson 13."""

import numpy as np
import torch
import torch.nn.functional as F
from attention import attention, softmax

keys = np.array([[0.6, 0.9], [1.0, 0.1], [0.1, 1.0], [0.1, 0.0]])
values = np.array([52.0, 535.0, 536.0, 40.0])


def test_matches_pytorch():
    for query in ([3.0, 0.0], [0.0, 3.0], [10.0, 0.0], [0.0, 0.0]):
        output, weights, _ = attention(np.array(query), keys, values)
        reference = F.scaled_dot_product_attention(
            torch.tensor([query], dtype=torch.float64), torch.tensor(keys),
            torch.tensor(values[:, None])).item()
        assert abs(output - reference) < 1e-10
        assert abs(weights.sum() - 1) < 1e-12


def test_softmax():
    np.testing.assert_allclose(softmax(np.array([0.0, 0.0])), [0.5, 0.5])


def test_readme(check_lesson_readme):
    assert check_lesson_readme(__file__, "attention.py") >= 5
