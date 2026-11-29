import numpy as np


def main():
    # Load our data set
    x_train = np.array([1.0, 2.0, 3.0])   #features: size of each house, in 1000s of square feet
    y_train = np.array([300.0, 500.0, 700.0])   #target value: price of each house, in £1000s

    # initialize parameters
    # w is how much the price goes up for each extra 1000 square feet
    # b is the starting price, before we add anything for size
    w_init = 0
    b_init = 0

    # some gradient descent settings
    # iterations is how many small steps we take
    # alpha is how big each step is (the "learning rate")
    iterations = 10000
    alpha = 1.0e-2

    # run gradient descent
    w_final, b_final, cost_history, parameters_history = gradient_descent(x_train, y_train, w_init, b_init, alpha, iterations)

    print(f"(w,b) found by gradient descent: ({w_final:8.4f},{b_final:8.4f})")


def cost_function(x, y, w, b):
    # Number of training examples (houses)
    m = x.shape[0]
    cost = 0

    # Calculating the sum of the squares
    # f_wb is our guess for one house: w times its size, plus b
    for i in range(m):
        f_wb = w * x[i] + b
        cost += (f_wb - y[i]) ** 2

    # Average the squares (and halve them, which makes the slopes below tidier)
    return 1/(2*m) * cost


def gradient_function(x, y, w, b):
    # Number of training examples
    m = x.shape[0]

    # initial declaration of the derivatives
    # dj_dw is how fast the cost changes when we nudge w
    # dj_db is how fast the cost changes when we nudge b
    dj_dw = 0
    dj_db = 0

    # calculating summation of the derivative functions
    for i in range(m):
        f_wb = w * x[i] + b
        dj_dw += (f_wb - y[i]) * x[i]
        dj_db += f_wb - y[i]

    # Turn the sums into averages
    dj_dw *= 1/m
    dj_db *= 1/m

    return dj_dw, dj_db


def gradient_descent(x, y, w_initial, b_initial, alpha, num_iters):
    # Arrays to store parameters and cost of each iteration of gradient descent
    cost_history = []
    parameters_history = []
    b = b_initial
    w = w_initial

    for i in range(num_iters):
        # Work out which way is downhill
        dj_dw, dj_db = gradient_function(x, y, w, b)

        # Take one small step downhill
        b = b - alpha * dj_db
        w = w - alpha * dj_dw

        # Save cost J(w, b) and updated parameters at each iteration
        cost_history.append(cost_function(x, y, w, b))
        parameters_history.append([w, b])

    return w, b, cost_history, parameters_history  # return updated parameters and gradient descent history


if __name__ == "__main__":
    main()
