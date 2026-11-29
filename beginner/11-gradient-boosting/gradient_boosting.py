import numpy as np


def main():
    # Load our data set
    x_train = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])   #features: hours of practice
    y_train = np.array([20.0, 35.0, 60.0, 70.0, 75.0, 78.0])   #target value: test score

    # some boosting settings
    # number_of_trees is how many small trees we add, one after another
    # alpha is how much of each tree's correction we keep (the "learning rate")
    number_of_trees = 50
    alpha = 3.0e-1

    # run gradient boosting
    f_0, stumps, cost_history, predictions_history = gradient_boosting(x_train, y_train, alpha, number_of_trees)

    print(f"first guess for everyone (the average score): {f_0:.4f}")
    print(f"cost after {number_of_trees} trees: {cost_history[-1]:.4f}")
    for i in range(x_train.shape[0]):
        f_x = predict(f_0, stumps, alpha, x_train[i])
        print(f"    {x_train[i]} hours: predicted {f_x:6.2f}, real {y_train[i]}")


def average(values):
    # Add everything up, then divide by how many there are
    m = values.shape[0]
    total = 0
    for i in range(m):
        total += values[i]
    return total / m


def fit_stump(x, r):
    # A stump is a tree with ONE question: "is x <= threshold?"
    # Each side predicts the average of the leftovers r on that side.
    m = x.shape[0]
    best_cost = None
    best_stump = None

    # Try every threshold halfway between two neighbouring values of x
    values = np.sort(x)
    for i in range(m - 1):
        threshold = (values[i] + values[i + 1]) / 2

        # Sort the leftovers into the two sides of the question
        left = []
        right = []
        for j in range(m):
            if x[j] <= threshold:
                left.append(r[j])
            else:
                right.append(r[j])
        left_value = average(np.array(left))
        right_value = average(np.array(right))

        # How wrong would this stump be? (sum of the squares, as in lesson 01)
        cost = 0
        for j in range(m):
            if x[j] <= threshold:
                cost += (r[j] - left_value) ** 2
            else:
                cost += (r[j] - right_value) ** 2

        if best_cost is None or cost < best_cost:
            best_cost = cost
            best_stump = [threshold, left_value, right_value]

    return best_stump   # [threshold, value if x <= threshold, value if x > threshold]


def stump_predict(stump, x_i):
    # Answer the stump's one question
    threshold, left_value, right_value = stump
    if x_i <= threshold:
        return left_value
    return right_value


def cost_function(y, f):
    # Number of examples
    m = y.shape[0]
    cost = 0

    # Calculating the sum of the squares
    for i in range(m):
        cost += (f[i] - y[i]) ** 2

    return 1/(2*m) * cost


def gradient_boosting(x, y, alpha, number_of_trees):
    # Number of examples
    m = x.shape[0]

    # Lists to store the stumps, the cost and the predictions after each tree
    stumps = []
    cost_history = []
    predictions_history = []

    # Start by guessing the average for everyone
    f_0 = average(y)
    f = np.zeros(m)
    for i in range(m):
        f[i] = f_0

    for t in range(number_of_trees):
        # The leftovers (residuals): how far each guess still is from the truth
        r = np.zeros(m)
        for i in range(m):
            r[i] = y[i] - f[i]

        # Fit a stump to the leftovers, and add a small part of it to every guess
        stump = fit_stump(x, r)
        for i in range(m):
            f[i] = f[i] + alpha * stump_predict(stump, x[i])
        stumps.append(stump)

        # Save the cost and the guesses after this tree
        cost_history.append(cost_function(y, f))
        predictions_history.append(f.copy())

    return f_0, stumps, cost_history, predictions_history   # starting guess, every stump, and history


def predict(f_0, stumps, alpha, x_i):
    # Start from the average, then add a small part of every stump's answer
    f_x = f_0
    for stump in stumps:
        f_x += alpha * stump_predict(stump, x_i)

    return f_x


if __name__ == "__main__":
    main()
