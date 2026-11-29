import numpy as np


def main():
    # Load our data set
    # each row is one house: [size in 1000s of square feet, number of bedrooms]
    x_train = np.array([[1.0, 2.0],
                        [2.0, 3.0],
                        [3.0, 3.0],
                        [1.5, 1.0]])   #features
    y_train = np.array([300.0, 500.0, 650.0, 325.0])   #target value: price in £1000s

    # initialize parameters
    # w now has one weight for each feature, so it is an array
    w_init = np.zeros(x_train.shape[1])
    b_init = 0

    # some gradient descent settings
    iterations = 10000
    alpha = 5.0e-2

    # run gradient descent
    w_final, b_final, cost_history, parameters_history = gradient_descent(x_train, y_train, w_init, b_init, alpha, iterations)

    print(f"w found by gradient descent: [{w_final[0]:8.4f}, {w_final[1]:8.4f}]")
    print(f"b found by gradient descent: {b_final:8.4f}")


def predict(x_i, w, b):
    # Number of features
    n = x_i.shape[0]
    f_wb = 0

    # Each feature times its own weight, all added up
    for j in range(n):
        f_wb += w[j] * x_i[j]

    # Then add the starting price b
    f_wb += b

    return f_wb


def cost_function(x, y, w, b):
    # Number of training examples (houses)
    m = x.shape[0]
    cost = 0

    # Calculating the sum of the squares
    for i in range(m):
        f_wb = predict(x[i], w, b)
        cost += (f_wb - y[i]) ** 2

    return 1/(2*m) * cost


def gradient_function(x, y, w, b):
    # m is the number of examples, n is the number of features
    m = x.shape[0]
    n = x.shape[1]

    # initial declaration of the derivatives
    # dj_dw has one slope for each weight
    dj_dw = np.zeros(n)
    dj_db = 0

    # calculating summation of the derivative functions
    for i in range(m):
        f_wb = predict(x[i], w, b)
        error = f_wb - y[i]

        # Each weight's slope uses its own feature
        for j in range(n):
            dj_dw[j] += error * x[i, j]
        dj_db += error

    # Turn the sums into averages
    dj_dw *= 1/m
    dj_db *= 1/m

    return dj_dw, dj_db


def gradient_descent(x, y, w_initial, b_initial, alpha, num_iters):
    # Arrays to store parameters and cost of each iteration of gradient descent
    cost_history = []
    parameters_history = []
    b = b_initial
    w = w_initial.copy()   # copy, so we do not change w_init by accident

    for i in range(num_iters):
        # Work out which way is downhill for every weight and for b
        dj_dw, dj_db = gradient_function(x, y, w, b)

        # Take one small step downhill
        b = b - alpha * dj_db
        w = w - alpha * dj_dw

        # Save cost J(w, b) and updated parameters at each iteration
        cost_history.append(cost_function(x, y, w, b))
        parameters_history.append([w.copy(), b])

    return w, b, cost_history, parameters_history  # return updated parameters and gradient descent history


if __name__ == "__main__":
    main()
