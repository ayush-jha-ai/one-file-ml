import numpy as np


def main():
    # Load our data set: the "exactly one switch is on" puzzle (called XOR)
    x_train = np.array([[0.0, 0.0],
                        [0.0, 1.0],
                        [1.0, 0.0],
                        [1.0, 1.0]])   #features: is switch A on? is switch B on?
    y_train = np.array([0, 1, 1, 0])   #target value: 1 if exactly one switch is on

    # initialize parameters
    # W1[k, j] connects input k to hidden neuron j; b1[j] is hidden neuron j's starting value
    # W2[j] connects hidden neuron j to the output; b2 is the output's starting value
    # They start as small random numbers: if they all started equal, every hidden
    # neuron would learn exactly the same thing
    hidden_units = 3
    rng = np.random.default_rng(1)
    W1_init = rng.normal(0, 1, (2, hidden_units))
    b1_init = np.zeros(hidden_units)
    W2_init = rng.normal(0, 1, hidden_units)
    b2_init = 0

    # some gradient descent settings
    iterations = 10000
    alpha = 1.0

    # run gradient descent
    W1, b1, W2, b2, cost_history = gradient_descent(x_train, y_train, W1_init, b1_init, W2_init, b2_init, alpha, iterations)

    print(f"cost after {iterations} steps: {cost_history[-1]:.4f}")
    for i in range(x_train.shape[0]):
        a1, f_wb = forward(x_train[i], W1, b1, W2, b2)
        print(f"    switches {x_train[i]}: network says {f_wb:.3f}, answer {y_train[i]}")


def sigmoid(z):
    # Squash any number into the range 0 to 1 (as in lesson 04)
    return 1 / (1 + np.exp(-z))


def forward(x_i, W1, b1, W2, b2):
    # n is the number of inputs, h is the number of hidden neurons
    n = W1.shape[0]
    h = W1.shape[1]

    # Layer 1: each hidden neuron is a little logistic regression on the inputs
    a1 = np.zeros(h)
    for j in range(h):
        z = b1[j]
        for k in range(n):
            z += W1[k, j] * x_i[k]
        a1[j] = sigmoid(z)

    # Layer 2: the output neuron is a logistic regression on the hidden neurons
    z = b2
    for j in range(h):
        z += W2[j] * a1[j]
    f_wb = sigmoid(z)

    return a1, f_wb   # hidden neurons' outputs, and the network's final answer


def cost_function(x, y, W1, b1, W2, b2):
    # Number of training examples
    m = x.shape[0]
    cost = 0

    # Adding up how surprised we are by each real answer (as in lesson 04)
    for i in range(m):
        a1, f_wb = forward(x[i], W1, b1, W2, b2)
        cost += -y[i] * np.log(f_wb) - (1 - y[i]) * np.log(1 - f_wb)

    return 1/m * cost


def gradient_function(x, y, W1, b1, W2, b2):
    # m is the number of examples, n the number of inputs, h the number of hidden neurons
    m = x.shape[0]
    n = W1.shape[0]
    h = W1.shape[1]

    # initial declaration of the derivatives (one for every weight)
    dj_dW1 = np.zeros((n, h))
    dj_db1 = np.zeros(h)
    dj_dW2 = np.zeros(h)
    dj_db2 = 0

    for i in range(m):
        a1, f_wb = forward(x[i], W1, b1, W2, b2)

        # The output's error: exactly as in logistic regression
        error2 = f_wb - y[i]
        for j in range(h):
            dj_dW2[j] += error2 * a1[j]
        dj_db2 += error2

        # Pass the blame back: each hidden neuron gets a share of the error,
        # in proportion to its weight W2[j], times how much it could change (a1 * (1 - a1))
        for j in range(h):
            error1 = error2 * W2[j] * a1[j] * (1 - a1[j])
            for k in range(n):
                dj_dW1[k, j] += error1 * x[i, k]
            dj_db1[j] += error1

    # Turn the sums into averages
    dj_dW1 *= 1/m
    dj_db1 *= 1/m
    dj_dW2 *= 1/m
    dj_db2 *= 1/m

    return dj_dW1, dj_db1, dj_dW2, dj_db2


def gradient_descent(x, y, W1_initial, b1_initial, W2_initial, b2_initial, alpha, num_iters):
    # List to store the cost of each iteration of gradient descent
    cost_history = []
    W1 = W1_initial.copy()
    b1 = b1_initial.copy()
    W2 = W2_initial.copy()
    b2 = b2_initial

    for i in range(num_iters):
        dj_dW1, dj_db1, dj_dW2, dj_db2 = gradient_function(x, y, W1, b1, W2, b2)

        # Take one small step downhill for every weight
        W1 = W1 - alpha * dj_dW1
        b1 = b1 - alpha * dj_db1
        W2 = W2 - alpha * dj_dW2
        b2 = b2 - alpha * dj_db2

        # Save cost J at each iteration
        cost_history.append(cost_function(x, y, W1, b1, W2, b2))

    return W1, b1, W2, b2, cost_history   # trained weights, and the cost after every step


if __name__ == "__main__":
    main()
