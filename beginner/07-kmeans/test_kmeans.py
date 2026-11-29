"""Checks for lesson 07."""

import numpy as np
from kmeans import run_kmeans
from sklearn.cluster import KMeans

x_train = np.array([[1.0, 1.0], [1.5, 2.0], [1.0, 1.5], [5.0, 6.0], [5.5, 5.0], [6.0, 6.0]])


def test_matches_sklearn_from_the_same_start():
    for start in ([[1.0, 1.0], [1.5, 2.0]], [[5.0, 6.0], [1.0, 1.5]], [[1.0, 1.0], [1.5, 2.0],
                                                                        [1.0, 1.5]]):
        start = np.array(start)
        centroids, idx, cost_history, _ = run_kmeans(x_train, start, 10)
        reference = KMeans(len(start), init=start, n_init=1, algorithm="lloyd").fit(x_train)
        np.testing.assert_allclose(centroids, reference.cluster_centers_, atol=1e-12)
        np.testing.assert_array_equal(idx, reference.labels_)
        assert np.all(np.diff(cost_history) <= 1e-12)


def test_readme(check_lesson_readme):
    assert check_lesson_readme(__file__, "kmeans.py") >= 5
