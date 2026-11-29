import numpy as np


def main():
    # Load our data set
    x_train = np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0])   #features: size of each tumour, in cm
    y_train = np.array([0, 0, 1, 0, 1, 1])   #target value: 1 = harmful, 0 = harmless

    # initialize parameters
    w_init = 0
    b_init = 0

    # some gradient descent settings
    iterations = 10000
    alpha = 1.0e-1

    # run gradient descent
    w_final, b_final, cost_history, parameters_history = gradient_descent(x_train, y_train, w_init, b_init, alpha, iterations)

    print(f"(w,b) found by gradient descent: ({w_final:8.4f},{b_final:8.4f})")

    # How sure is the model about each tumour?
    for i in range(x_train.shape[0]):
        f_wb = sigmoid(w_final * x_train[i] + b_final)
        print(f"tumour of {x_train[i]} cm: chance it is harmful = {f_wb:.2f}")


def sigmoid(z):
    # Squash any number into the range 0 to 1:
    # big positive z gives nearly 1, big negative z gives nearly 0, z = 0 gives 0.5
    return 1 / (1 + np.exp(-z))


def cost_function(x, y, w, b):
    # Number of training examples (tumours)
    m = x.shape[0]
    cost = 0

    # Adding up how surprised we are by each real answer
    for i in range(m):
        z = w * x[i] + b
        f_wb = sigmoid(z)
        cost += -y[i] * np.log(f_wb) - (1 - y[i]) * np.log(1 - f_wb)

    return 1/m * cost


def gradient_function(x, y, w, b):
    # Number of training examples
    m = x.shape[0]

    # initial declaration of the derivatives
    dj_dw = 0
    dj_db = 0

    # calculating summation of the derivative functions
    # (they look just like linear regression's, but f_wb now goes through sigmoid)
    for i in range(m):
        f_wb = sigmoid(w * x[i] + b)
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
