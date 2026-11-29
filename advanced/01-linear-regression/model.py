import numpy as np


def main():
    # Load our data set
    # each row is one house: [size in 1000s of square feet, bedrooms, age in decades]
    x_train = np.array([[2.1, 3.0, 1.0],
                        [1.4, 2.0, 4.0],
                        [3.0, 4.0, 0.5],
                        [1.9, 3.0, 2.0],
                        [2.6, 3.0, 3.0],
                        [1.2, 1.0, 1.5]])   #features
    y_train = np.array([465.0, 270.0, 640.0, 390.0, 470.0, 245.0])   #target value: price in £1000s

    # initialize parameters (one weight per feature, as in beginner lesson 02)
    w_init = np.zeros(x_train.shape[1])
    b_init = 0

    # some gradient descent settings
    # In the beginner lessons we picked alpha by trial and error. Here we work out the
    # exact largest step that still converges (see README), and use 90% of it.
    alpha = 0.9 * max_stable_learning_rate(x_train)
    iterations = 20000

    # run gradient descent
    w_final, b_final, cost_history, parameters_history = gradient_descent(x_train, y_train, w_init, b_init, alpha, iterations)

    # the exact answer in one step, from the normal equation, to compare against
    w_exact, b_exact = normal_equation(x_train, y_train)

    print(f"largest stable alpha: {max_stable_learning_rate(x_train):.4f}, used: {alpha:.4f}")
    print(f"w, b found by gradient descent: {np.round(w_final, 4)}, {b_final:8.4f}")
    print(f"w, b from the normal equation:  {np.round(w_exact, 4)}, {b_exact:8.4f}")


def cost_function(x, y, w, b):
    # Number of training examples
    m = x.shape[0]

    # The beginner version looped over examples i and features j to build f_wb.
    # "x @ w" (matrix times vector) does both loops at once: for every row i it
    # works out sum over j of x[i, j] * w[j]. Adding b adds it to every row.
    f_wb = x @ w + b

    # Calculating the sum of the squares (np.sum adds up the whole array)
    cost = np.sum((f_wb - y) ** 2)

    return 1/(2*m) * cost


def gradient_function(x, y, w, b):
    # Number of training examples
    m = x.shape[0]

    # error[i] = f_wb(x[i]) - y[i], for every example at once
    error = x @ w + b - y

    # The beginner loop was: for each i, for each j, dj_dw[j] += error[i] * x[i, j].
    # x.T is x turned on its side (rows become columns), so "x.T @ error" works out
    # sum over i of x[i, j] * error[i] for every feature j in one go.
    dj_dw = x.T @ error
    dj_db = np.sum(error)

    dj_dw *= 1/m
    dj_db *= 1/m

    return dj_dw, dj_db


def gradient_descent(x, y, w_initial, b_initial, alpha, num_iters):
    # Arrays to store parameters and cost of each iteration of gradient descent
    cost_history = []
    parameters_history = []
    w = np.array(w_initial, dtype=float)   # a fresh copy, so w_initial is never changed
    b = float(b_initial)

    for i in range(num_iters):
        dj_dw, dj_db = gradient_function(x, y, w, b)

        # Every weight moves at once, because w and dj_dw are arrays of the same length
        b = b - alpha * dj_db
        w = w - alpha * dj_dw

        # Save cost J(w, b) and updated parameters at each iteration
        cost_history.append(cost_function(x, y, w, b))
        parameters_history.append([w.copy(), b])

    return w, b, cost_history, parameters_history  # return updated parameters and gradient descent history


def add_bias_column(x):
    # A = [x | 1]: stick a column of ones on the right. Then b behaves like one more
    # weight (always multiplied by 1), so w and b can be handled together as
    # one list theta = (w, b).
    return np.column_stack([x, np.ones(x.shape[0])])


def normal_equation(x, y):
    # At the bottom of the bowl every slope is zero. Writing that down for all
    # weights at once gives the "normal equations": (A^T A) theta = A^T y.
    A = add_bias_column(x)

    # np.linalg.solve finds the theta that makes (A^T A) theta equal to A^T y,
    # like solving 3t = 6 for t, but for many numbers at once
    theta = np.linalg.solve(A.T @ A, A.T @ y)

    return theta[:-1], theta[-1]   # w is everything except the last number; b is the last


def max_stable_learning_rate(x):
    # How curved is the cost bowl? For this cost the curvature is the same everywhere:
    # it is the matrix H = (1/m) A^T A (called the Hessian).
    m = x.shape[0]
    A = add_bias_column(x)
    H = 1/m * A.T @ A

    # Each eigenvalue of H is the curvature along one direction of the bowl.
    # A step bigger than 2 / (the largest curvature) overshoots in that direction
    # and makes things worse every time, so that is the exact limit for alpha.
    # (eigvalsh is the eigenvalue function for symmetric matrices like H.)
    return 2 / np.linalg.eigvalsh(H).max()


if __name__ == "__main__":
    main()
