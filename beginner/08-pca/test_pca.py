"""Checks for lesson 08."""

import numpy as np
from pca import centre_data, find_best_direction, total_variance
from sklearn.decomposition import PCA

x_train = np.array([[1.30, 1.28], [1.38, 1.40], [1.42, 1.39], [1.50, 1.53], [1.25, 1.22],
                    [1.45, 1.48]])


def test_direction_within_one_degree_of_sklearn():
    x_centred, _ = centre_data(x_train)
    best_angle, _, spread_history = find_best_direction(x_centred, 180)
    v = PCA(1).fit(x_train).components_[0]
    exact = np.degrees(np.arctan2(v[1], v[0])) % 180
    assert abs(best_angle - exact) <= 1
    kept = spread_history[best_angle] / total_variance(x_centred)
    assert abs(kept - PCA(2).fit(x_train).explained_variance_ratio_[0]) < 1e-3


def test_readme(check_lesson_readme):
    assert check_lesson_readme(__file__, "pca.py") >= 5
