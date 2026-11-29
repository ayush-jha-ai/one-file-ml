import numpy as np


def main():
    # Load our data set
    # each row is one house: [size in square feet, number of bedrooms]
    x_train = np.array([[1000.0, 2.0],
                        [2000.0, 3.0],
                        [3000.0, 3.0],
                        [1500.0, 1.0]])   #features
    y_train = np.array([300.0, 500.0, 650.0, 325.0])   #target value: price in £1000s

    # scale the features so they are all about the same size
    # mu is the average of each feature, sigma is how spread out it is
    x_norm, mu, sigma = zscore_normalize_features(x_train)

    # initialize parameters
    w_init = np.zeros(x_train.shape[1])
    b_init = 0

    # some gradient descent settings
    iterations = 1000
    alpha_raw = 1.0e-7     # the raw sizes are huge, so the steps must be tiny
    alpha_scaled = 1.0e-1  # after scaling, much bigger steps are safe

    # run gradient descent on the raw features
    w_raw, b_raw, cost_history_raw, parameters_history_raw = gradient_descent(x_train, y_train, w_init, b_init, alpha_raw, iterations)

    # run gradient descent on the scaled features
    w_final, b_final, cost_history, parameters_history = gradient_descent(x_norm, y_train, w_init, b_init, alpha_scaled, iterations)

    print(f"cost after {iterations} steps, raw features:    {cost_history_raw[-1]:10.4f}")
    print(f"cost after {iterations} steps, scaled features: {cost_history[-1]:10.4f}")

    # A new house must be scaled in exactly the same way before we predict
    x_house = np.array([2500.0, 4.0])
    x_house_norm = (x_house - mu) / sigma
    print(f"predicted price of a 2500 square foot, 4 bedroom house: £{predict(x_house_norm, w_final, b_final):6.1f}k")


def zscore_normalize_features(x):
    # m is the number of examples, n is the number of features
    m = x.shape[0]
    n = x.shape[1]
    mu = np.zeros(n)
    sigma = np.zeros(n)

    # The average (mean) of each feature
    for j in range(n):
        for i in range(m):
            mu[j] += x[i, j]
        mu[j] *= 1/m

    # How spread out each feature is (its standard deviation):
    # the square root of the average squared distance from the mean
    for j in range(n):
        for i in range(m):
            sigma[j] += (x[i, j] - mu[j]) ** 2
        sigma[j] = np.sqrt(sigma[j] / m)

    # Take away the mean, then divide by the spread
    x_norm = np.zeros((m, n))
    for i in range(m):
        for j in range(n):
            x_norm[i, j] = (x[i, j] - mu[j]) / sigma[j]

    return x_norm, mu, sigma   # scaled features, plus the numbers needed to scale new data


def predict(x_i, w, b):
    # Number of features
    n = x_i.shape[0]
    f_wb = 0

    # Each feature times its own weight, all added up, then add b
    for j in range(n):
        f_wb += w[j] * x_i[j]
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

    return dj_dw, dj_db


def gradient_descent(x, y, w_initial, b_initial, alpha, num_iters):
    # Arrays to store parameters and cost of each iteration of gradient descent
    cost_history = []
    parameters_history = []
    b = b_initial
    w = w_initial.copy()

    for i in range(num_iters):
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
