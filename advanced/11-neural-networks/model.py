import numpy as np


def main():
    # Load our data set (the XOR switches from beginner lesson 12)
    x_train = np.array([[0.0, 0.0],
                        [0.0, 1.0],
                        [1.0, 0.0],
                        [1.0, 1.0]])   #features: is switch A on? is switch B on?
    y_train = np.array([0, 1, 1, 0])   #target value: 1 if exactly one switch is on

    # initialize parameters: 2 inputs -> 3 hidden neurons -> 2 outputs (one per class)
    params_init = init_params([2, 3, 2], np.random.default_rng(0))

    # some gradient descent settings
    alpha = 1.0
    iterations = 2000

    # run gradient descent, with backpropagation written for whole layers at once
    params, cost_history = gradient_descent(params_init, x_train, y_train, alpha, iterations, "tanh")

    print(f"cost after {iterations} steps: {cost_history[-1]:.4f}")
    print(f"predictions: {predict(params, x_train)}   (answers: {y_train})")

    # Part A in action: the slope of a * b + tanh(a) with respect to a, by the scalar engine
    a = Value(2.0)
    b = Value(-3.0)
    out = a * b + a.tanh()
    out.backward()
    print(f"d/da of (a * b + tanh(a)) at a = 2, b = -3: {a.grad:.6f}  (= b + 1 - tanh(a)^2)")

# ------------------------------------------------- Part A: backpropagation for single numbers

class Value:
    # One number that remembers its parents and d(itself)/d(each parent) (local_grads).
    # The special __add__, __mul__, ... methods let us write a * b + c and record all that.

    def __init__(self, data, parents=(), local_grads=()):
        self.data = float(data)
        self.grad = 0.0                   # d(output)/d(this number), filled in by backward()
        self.parents = parents
        self.local_grads = local_grads

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        return Value(self.data + other.data, (self, other), (1.0, 1.0))            # d(a+b)/da = 1, d/db = 1

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        return Value(self.data * other.data, (self, other), (other.data, self.data))   # d(ab)/da = b, d/db = a

    def __pow__(self, k):                 # k is a plain number
        return Value(self.data ** k, (self,), (k * self.data ** (k - 1),))         # d(a^k)/da = k a^(k-1)

    def exp(self):
        e = np.exp(self.data)
        return Value(e, (self,), (e,))                                             # d(e^a)/da = e^a

    def log(self):
        return Value(np.log(self.data), (self,), (1 / self.data,))                 # d(log a)/da = 1/a

    def tanh(self):
        t = np.tanh(self.data)
        return Value(t, (self,), (1 - t ** 2,))                                    # d(tanh a)/da = 1 - tanh^2

    def relu(self):
        return Value(max(self.data, 0.0), (self,), (float(self.data > 0),))        # 1 if a > 0, else 0

    # These are built from the ones above, so need no slopes of their own (2 + a, a - b, a / b)
    __radd__ = __add__
    __rmul__ = __mul__

    def __sub__(self, other):
        return self + other * -1

    def __truediv__(self, other):
        return self * other ** -1

    def backward(self):
        # Put the numbers in an order where each comes after everything it was made from
        # (a "topological order"), then walk that order backwards applying the chain rule.
        order = []
        seen = set()

        def visit(v):
            if id(v) not in seen:
                seen.add(id(v))
                for parent in v.parents:
                    visit(parent)
                order.append(v)

        visit(self)
        self.grad = 1.0                                  # d(out)/d(out) = 1
        for v in reversed(order):
            for parent, local in zip(v.parents, v.local_grads, strict=True):
                # Chain rule. "+=" because a number used in several places collects
                # slope from every place it was used.
                parent.grad += local * v.grad


# ------------------------------------------------- Part B: backpropagation for whole layers

# Each activation, and its slope (worked out from Z, or from A = act(Z))
ACTIVATIONS = {
    "tanh": (np.tanh, lambda Z, A: 1 - A ** 2),
    "relu": (lambda Z: np.maximum(Z, 0), lambda Z, A: (Z > 0).astype(float)),
}


def softmax(Z):
    # Turn each row of scores into chances that add up to 1. Taking away the row's
    # biggest score first changes nothing (it cancels) but stops e^Z overflowing.
    E = np.exp(Z - np.max(Z, axis=1, keepdims=True))
    return E / np.sum(E, axis=1, keepdims=True)


def init_params(sizes, rng):
    # One [W, b] per layer (W[k, j] joins input k to neuron j), random so the neurons differ
    params = []
    for l in range(len(sizes) - 1):
        n_in = sizes[l]
        n_out = sizes[l + 1]
        bound = np.sqrt(6 / (n_in + n_out))
        params.append([rng.uniform(-bound, bound, (n_in, n_out)), rng.uniform(-bound, bound, n_out)])
    return params


def forward(params, x, activation="tanh"):
    # Every example through every layer at once. The beginner lesson looped over neurons;
    # "A @ W + b" works out every neuron's weighted sum, for every example, in one go.
    act = ACTIVATIONS[activation][0]
    As = [x]                                         # A_0 = the inputs
    Zs = []
    for l in range(len(params)):
        W, b = params[l]
        Zs.append(As[-1] @ W + b)
        if l == len(params) - 1:
            As.append(softmax(Zs[-1]))               # last layer: chances for each class
        else:
            As.append(act(Zs[-1]))
    return As, Zs   # each layer's outputs, and each layer's weighted sums


def cost_and_gradients(params, x, y, activation="tanh", lambda_=0.0):
    # The cost (cross-entropy, plus lambda_/(2m) * sum of squared weights) and its slope
    # for every W and b, by backpropagation
    m = y.shape[0]
    As, Zs = forward(params, x, activation)
    P = As[-1]

    # log of the softmax, worked out so a chance that rounds to 0 never gives log(0)
    Z = Zs[-1] - np.max(Zs[-1], axis=1, keepdims=True)
    log_P = Z - np.log(np.sum(np.exp(Z), axis=1, keepdims=True))
    penalty = 0
    for W, b in params:
        penalty += np.sum(W ** 2)
    cost = -np.mean(log_P[np.arange(m), y]) + lambda_ / (2 * m) * penalty

    # The output layer's error: chances minus the one-hot answers, divided by m
    # (the same "f - y" as logistic regression, for every class at once)
    dZ = P.copy()
    dZ[np.arange(m), y] -= 1
    dZ /= m

    # Pass the error back one layer at a time, from the last layer to the first
    grads = [None] * len(params)
    for l in range(len(params) - 1, -1, -1):
        W, b = params[l]
        grads[l] = [As[l].T @ dZ + lambda_ / m * W, np.sum(dZ, axis=0)]
        if l > 0:
            dA = dZ @ W.T                                            # back through the weights
            dZ = dA * ACTIVATIONS[activation][1](Zs[l - 1], As[l])   # back through the activation

    return cost, grads


def gradient_descent(params_initial, x, y, alpha=0.1, num_iters=1000, activation="tanh", lambda_=0.0):
    # Full-batch gradient descent on every W and b at once
    params = []
    for W, b in params_initial:
        params.append([W.copy(), b.copy()])
    cost_history = []

    for i in range(num_iters):
        cost, grads = cost_and_gradients(params, x, y, activation, lambda_)
        for l in range(len(params)):
            params[l][0] = params[l][0] - alpha * grads[l][0]
            params[l][1] = params[l][1] - alpha * grads[l][1]
        cost_history.append(cost)                    # the cost before this step

    return params, cost_history


def predict(params, x, activation="tanh"):
    # The class with the highest chance
    return np.argmax(forward(params, x, activation)[0][-1], axis=1)


if __name__ == "__main__":
    main()
