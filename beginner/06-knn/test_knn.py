"""Checks for lesson 06."""

import numpy as np
from knn import distance, knn_predict, majority_vote
from sklearn.neighbors import KNeighborsClassifier

x_train = np.array([[7.0, 7.0], [7.5, 7.2], [6.8, 6.5], [5.5, 8.5], [6.0, 9.0], [5.0, 8.1]])
y_train = np.array([0, 0, 0, 1, 1, 1])


def test_matches_sklearn():
    rng = np.random.default_rng(0)
    for x_new in rng.uniform(4, 9, (50, 2)):
        for k in (1, 3, 5):
            prediction, _, _ = knn_predict(x_train, y_train, x_new, k)
            reference = KNeighborsClassifier(k, algorithm="brute").fit(x_train, y_train)
            assert prediction == reference.predict([x_new])[0]


def test_helpers():
    assert distance(np.array([0.0, 0.0]), np.array([3.0, 4.0])) == 5.0
    assert majority_vote([1, 0, 1]) == 1
    assert majority_vote([1, 0]) == 0


def test_readme(check_lesson_readme):
    assert check_lesson_readme(__file__, "knn.py") >= 5
