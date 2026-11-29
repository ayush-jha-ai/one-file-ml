"""Checks for lesson 11."""

import numpy as np
from gradient_boosting import gradient_boosting, predict
from sklearn.ensemble import GradientBoostingRegressor

x_train = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
y_train = np.array([20.0, 35.0, 60.0, 70.0, 75.0, 78.0])


def test_matches_sklearn_with_one_question_trees():
    f_0, stumps, cost_history, _ = gradient_boosting(x_train, y_train, 0.3, 50)
    reference = GradientBoostingRegressor(n_estimators=50, learning_rate=0.3, max_depth=1,
                                          random_state=0).fit(x_train[:, None], y_train)
    for x in np.linspace(0, 7, 71):
        assert abs(predict(f_0, stumps, 0.3, x) - reference.predict([[x]])[0]) < 1e-10
    assert np.all(np.diff(cost_history) <= 1e-12)


def test_readme(check_lesson_readme):
    assert check_lesson_readme(__file__, "gradient_boosting.py") >= 5
