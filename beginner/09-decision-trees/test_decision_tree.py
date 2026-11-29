"""Checks for lesson 09."""

import numpy as np
from decision_tree import best_split, build_tree, gini, predict
from sklearn.tree import DecisionTreeClassifier

x_train = np.array([[4.0, 5.0], [6.0, 9.0], [7.0, 10.0], [5.0, 13.0], [33.0, 7.0],
                    [25.0, 8.0]])
y_train = np.array([0, 0, 0, 1, 1, 1])


def test_same_predictions_as_sklearn_everywhere():
    tree = build_tree(x_train, y_train, 0, 2)
    reference = DecisionTreeClassifier(max_depth=2, random_state=0).fit(x_train, y_train)
    grid = np.array([[a, b] for a in np.linspace(1, 35, 40) for b in np.linspace(3, 14, 40)])
    ours = np.array([predict(tree, g) for g in grid])
    np.testing.assert_array_equal(ours, reference.predict(grid))


def test_gini_and_root_question():
    assert gini(np.array([0, 0, 1, 1])) == 0.5 and gini(np.array([1, 1])) == 0
    assert best_split(x_train, y_train) == (0, 16.0, 0.25)


def test_readme(check_lesson_readme):
    assert check_lesson_readme(__file__, "decision_tree.py") >= 5
