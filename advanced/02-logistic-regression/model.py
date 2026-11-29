import numpy as np


def main():
    # Load our data set
    # each row is one tumour: [size in cm, roughness score]
    x_train = np.array([[0.5, 1.0],
                        [1.0, 2.0],
                        [1.5, 1.5],
                        [2.0, 1.5],
                        [2.5, 2.0],
                        [3.0, 3.5]])   #features
    y_train = np.array([0, 0, 1, 0, 1, 1])   #target value: 1 = harmful, 0 = harmless

    # initialize parameters
    w_init = np.zeros(x_train.shape[1])
    b_init = 0

    # some training settings
    # lambda_ is the penalty on big weights (0 = none), as in beginner lesson 05
    alpha = 1.0e-1
    iterations = 10000
    lambda_ = 0.0

    # run gradient descent (many small steps) and Newton's method (a few big, clever steps)
    w_gd, b_gd, cost_history, parameters_history = gradient_descent(x_train, y_train, w_init, b_init, alpha, iterations, lambda_)
    w_nt, b_nt, cost_history_nt, parameters_history_nt = newtons_method(x_train, y_train, w_init, b_init, 8, lambda_)

    print(f"gradient descent, {iterations} steps: w = {np.round(w_gd, 4)}, b = {b_gd:8.4f}")
    print(f"Newton's method,   8 steps:     w = {np.round(w_nt, 4)}, b = {b_nt:8.4f}")
    print(f"chance each tumour is harmful: {np.round(predict_probability(x_train, w_nt, b_nt), 2)}")


def sigmoid(z):
    # g(z) = 1 / (1 + e^-z), squashing any number into 0..1 (beginner lesson 04).
    # For very negative z, e^-z would overflow, so there we use the equal form e^z / (1 + e^z).
    g = np.zeros(z.shape)
    positive = z >= 0
    g[positive] = 1 / (1 + np.exp(-z[positive]))
    e_z = np.exp(z[~positive])           # ~ means "not": the entries where z < 0
    g[~positive] = e_z / (1 + e_z)
    return g


def predict_probability(x, w, b):
    # f_wb for every example at once: the chance that each one is class 1
    return sigmoid(x @ w + b)


def predict(x, w, b, threshold=0.5):
    # Say 1 when the chance is at least the threshold, otherwise 0
    return (predict_probability(x, w, b) >= threshold).astype(int)


def cost_function(x, y, w, b, lambda_):
    # Number of training examples
    m = x.shape[0]
    z = x @ w + b

    # The "surprise" cost of lesson 04, -[y log f + (1 - y) log(1 - f)], written as
    # log(1 + e^z) - y z. It is the same number, but it never takes log(0) when f
    # rounds to exactly 0 or 1. np.logaddexp(0, z) is log(e^0 + e^z) = log(1 + e^z).
    cost = np.sum(np.logaddexp(0, z) - y * z)

    # The penalty for big weights (b is left alone), as in lesson 05
    penalty = lambda_/2 * np.sum(w ** 2)

    return 1/m * (cost + penalty)


def gradient_function(x, y, w, b, lambda_):
    # Number of training examples
    m = x.shape[0]

    # error = f_wb - y for every example: the same shape of formula as linear regression
    error = predict_probability(x, w, b) - y

    # x.T @ error does the loop "sum over i of error[i] * x[i, j]" for every feature j
    dj_dw = x.T @ error + lambda_ * w
    dj_db = np.sum(error)

    dj_dw *= 1/m
    dj_db *= 1/m

    return dj_dw, dj_db


def hessian(x, w, b, lambda_):
    # The Hessian H holds the second slopes: how each slope changes when each
    # parameter changes. Newton's method uses it to see how curved the cost is.
    m = x.shape[0]
    A = np.column_stack([x, np.ones(m)])     # [x | 1], so b acts like one more weight
    f_wb = predict_probability(x, w, b)
    s = f_wb * (1 - f_wb)                    # the slope of the sigmoid for each example

    # H = (1/m) A^T S A, where S has s down its diagonal. Multiplying the columns
    # of A^T by s does that without building the m-by-m matrix S.
    H = (A.T * s) @ A

    # The penalty adds lambda_ to the diagonal for the weights, but not for b
    H[:-1, :-1] += lambda_ * np.eye(x.shape[1])

    return 1/m * H


def gradient_descent(x, y, w_initial, b_initial, alpha, num_iters, lambda_):
    # Arrays to store parameters and cost of each iteration of gradient descent
    cost_history = []
    parameters_history = []
    w = np.array(w_initial, dtype=float)
    b = float(b_initial)

    for i in range(num_iters):
        dj_dw, dj_db = gradient_function(x, y, w, b, lambda_)

        b = b - alpha * dj_db
        w = w - alpha * dj_dw

        # Save cost J(w, b) and updated parameters at each iteration
        cost_history.append(cost_function(x, y, w, b, lambda_))
        parameters_history.append([w.copy(), b])

    return w, b, cost_history, parameters_history  # return updated parameters and gradient descent history


def newtons_method(x, y, w_initial, b_initial, num_iters, lambda_):
    # Arrays to store parameters and cost of each iteration
    cost_history = []
    parameters_history = []
    w = np.array(w_initial, dtype=float)
    b = float(b_initial)

    for i in range(num_iters):
        dj_dw, dj_db = gradient_function(x, y, w, b, lambda_)

        # Instead of a fixed step alpha, jump to the bottom of the bowl that best
        # matches the cost here: step = H^-1 times the slopes. np.linalg.solve finds
        # that step without computing H^-1 itself. np.append joins dj_dw and dj_db.
        step = np.linalg.solve(hessian(x, w, b, lambda_), np.append(dj_dw, dj_db))
        w = w - step[:-1]
        b = b - step[-1]

        # Save cost J(w, b) and updated parameters at each iteration
        cost_history.append(cost_function(x, y, w, b, lambda_))
        parameters_history.append([w.copy(), b])

    return w, b, cost_history, parameters_history  # return updated parameters and history


if __name__ == "__main__":
    main()
