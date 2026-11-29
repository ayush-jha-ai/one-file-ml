import numpy as np


def main():
    # Load our data set
    x_train = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])   #features: how much warmer than usual it was (-1 = colder, +1 = warmer)
    y_train = np.array([0.2, -0.6, 0.4, 0.0, 1.3])   #target value: extra ice creams sold, in 100s

    # Four more days we did NOT train on, to check the model on new data
    x_test = np.array([-0.75, -0.25, 0.25, 0.75])   #features
    y_test = np.array([-0.25, 0.05, 0.35, 0.65])   #target value

    # turn x into the features x, x^2, x^3, x^4 so the model can bend
    degree = 4
    x_poly = make_polynomial_features(x_train, degree)
    x_test_poly = make_polynomial_features(x_test, degree)

    # initialize parameters
    w_init = np.zeros(degree)
    b_init = 0

    # some gradient descent settings
    iterations = 10000
    alpha = 5.0e-1
    # lambda_ is how strongly we push the weights to stay small
    # (the underscore is there because "lambda" is a reserved word in Python)
    lambda_values = [0.0, 0.1]

    # run gradient descent, once with no push and once with a push
    for lambda_ in lambda_values:
        w_final, b_final, cost_history, parameters_history = gradient_descent(x_poly, y_train, w_init, b_init, alpha, iterations, lambda_)

        # check how wrong the model is on the training days and on the new days
        train_cost = cost_function(x_poly, y_train, w_final, b_final, 0)
        test_cost = cost_function(x_test_poly, y_test, w_final, b_final, 0)

        print(f"lambda_ = {lambda_}: w = {np.round(w_final, 2)}, b = {b_final:.2f}")
        print(f"    cost on training days: {train_cost:.4f}    cost on new days: {test_cost:.4f}")


def make_polynomial_features(x, degree):
    # Number of examples
    m = x.shape[0]
    x_poly = np.zeros((m, degree))

    # Column j holds x to the power (j + 1): x, x^2, x^3, ...
    for i in range(m):
        for j in range(degree):
            x_poly[i, j] = x[i] ** (j + 1)

    return x_poly


def predict(x_i, w, b):
    # Number of features
    n = x_i.shape[0]
    f_wb = 0

    # Each feature times its own weight, all added up, then add b
    for j in range(n):
        f_wb += w[j] * x_i[j]
    f_wb += b

    return f_wb


def cost_function(x, y, w, b, lambda_):
    # m is the number of examples, n is the number of features
    m = x.shape[0]
    n = x.shape[1]
    cost = 0

    # Calculating the sum of the squares (how wrong we are, as before)
    for i in range(m):
        f_wb = predict(x[i], w, b)
        cost += (f_wb - y[i]) ** 2
    cost = 1/(2*m) * cost

    # Adding a penalty for big weights (b is left alone)
    penalty = 0
    for j in range(n):
        penalty += w[j] ** 2
    penalty = lambda_/(2*m) * penalty

    return cost + penalty


def gradient_function(x, y, w, b, lambda_):
    # m is the number of examples, n is the number of features
    m = x.shape[0]
    n = x.shape[1]

    # initial declaration of the derivatives
    dj_dw = np.zeros(n)
    dj_db = 0

    # calculating summation of the derivative functions
    for i in range(m):
        f_wb = predict(x[i], w, b)
        error = f_wb - y[i]
        for j in range(n):
            dj_dw[j] += error * x[i, j]
        dj_db += error

    # Turn the sums into averages
    dj_dw *= 1/m
    dj_db *= 1/m

    # The penalty pulls every weight a little towards 0
    for j in range(n):
        dj_dw[j] += lambda_/m * w[j]

    return dj_dw, dj_db


def gradient_descent(x, y, w_initial, b_initial, alpha, num_iters, lambda_):
    # Arrays to store parameters and cost of each iteration of gradient descent
    cost_history = []
    parameters_history = []
    b = b_initial
    w = w_initial.copy()

    for i in range(num_iters):
        dj_dw, dj_db = gradient_function(x, y, w, b, lambda_)

        # Take one small step downhill
        b = b - alpha * dj_db
        w = w - alpha * dj_dw

        # Save cost J(w, b) and updated parameters at each iteration
        cost_history.append(cost_function(x, y, w, b, lambda_))
        parameters_history.append([w.copy(), b])

    return w, b, cost_history, parameters_history  # return updated parameters and gradient descent history


if __name__ == "__main__":
    main()
