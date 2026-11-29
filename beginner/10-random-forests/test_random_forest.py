"""Checks for lesson 10."""

import numpy as np
from random_forest import build_forest, forest_predict

x_train = np.array([[4.0, 5.0], [6.0, 9.0], [7.0, 10.0], [5.0, 13.0], [33.0, 7.0],
                    [25.0, 8.0]])
y_train = np.array([0, 0, 0, 1, 1, 1])


def test_main_example_votes():
    forest = build_forest(x_train, y_train, 7, 2, np.random.default_rng(0))
    prediction, votes = forest_predict(forest, np.array([6.0, 12.0]))
    assert votes == [0, 1, 1, 0, 0, 0, 1] and prediction == 0


def test_same_seed_same_forest_and_vote_is_majority():
    a = build_forest(x_train, y_train, 15, 2, np.random.default_rng(3))
    b = build_forest(x_train, y_train, 15, 2, np.random.default_rng(3))
    assert a == b
    for x_new in np.random.default_rng(1).uniform([1, 3], [35, 14], (30, 2)):
        prediction, votes = forest_predict(a, x_new)
        assert prediction == int(sum(votes) > len(votes) / 2)


def test_readme(check_lesson_readme):
    assert check_lesson_readme(__file__, "random_forest.py") >= 5
