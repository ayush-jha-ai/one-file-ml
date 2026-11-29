"""Checks for lesson 03."""

import numpy as np
from feature_scaling import gradient_descent, predict, zscore_normalize_features
from sklearn.preprocessing import StandardScaler

x_train = np.array([[1000.0, 2.0], [2000.0, 3.0], [3000.0, 3.0], [1500.0, 1.0]])
y_train = np.array([300.0, 500.0, 650.0, 325.0])


def test_scaling_matches_sklearn():
    x_norm, mu, sigma = zscore_normalize_features(x_train)
    np.testing.assert_allclose(x_norm, StandardScaler().fit_transform(x_train), atol=1e-12)
    np.testing.assert_allclose(mu, x_train.mean(axis=0))
    np.testing.assert_allclose(sigma, x_train.std(axis=0))


def test_scaled_is_far_faster_than_raw():
    x_norm, mu, sigma = zscore_normalize_features(x_train)
    _, _, raw, _ = gradient_descent(x_train, y_train, np.zeros(2), 0, 1.0e-7, 1000)
    w, b, scaled, _ = gradient_descent(x_norm, y_train, np.zeros(2), 0, 1.0e-1, 1000)
    assert raw[-1] > 1000 and scaled[-1] < 1e-10
    # same answer as lesson 02 for the new house: 150 * 2.5 + 50 * 4 + 50
    assert abs(predict((np.array([2500.0, 4.0]) - mu) / sigma, w, b) - 625.0) < 1e-6


def test_readme(check_lesson_readme):
    assert check_lesson_readme(__file__, "feature_scaling.py") >= 6
