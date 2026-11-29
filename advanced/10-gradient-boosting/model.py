import numpy as np


def main():
    # Load our data set (the students from beginner lesson 11)
    x_train = np.array([[1.0], [2.0], [3.0], [4.0], [5.0], [6.0]])   #features: hours of practice
    y_train = np.array([20.0, 35.0, 60.0, 70.0, 75.0, 78.0])          #target value: test score

    # some boosting settings
    # loss: "squared_error" for numbers, "log_loss" for yes/no; max_depth 1 = one-question trees
    loss = "squared_error"
    number_of_trees = 50
    alpha = 3.0e-1
    max_depth = 1

    # run gradient boosting
    model = gradient_boosting(x_train, y_train, loss, number_of_trees, alpha, max_depth)

    print(f"first guess for everyone: {model['f_0']:.4f}")
    print(f"cost after {number_of_trees} trees: {model['cost_history'][-1]:.4f}")
    print(f"predictions: {np.round(predict(model, x_train), 2)}")


def sigmoid(z):
    # g(z) = 1 / (1 + e^-z), written as 0.5 (1 + tanh(z / 2)), which is the same number
    # but never overflows for very large or very negative z
    return 0.5 * (1 + np.tanh(0.5 * z))


def best_split(x, r, min_leaf):
    # The question "is x_j <= threshold?" that leaves the smallest total squared error of
    # the leftovers r on its two sides. Returns (feature, threshold), or None.
    m = r.shape[0]
    best = None
    best_sse = np.inf
    for j in range(x.shape[1]):
        order = np.argsort(x[:, j], kind="stable")
        x_sorted = x[order, j]
        r_sorted = r[order]

        # Running totals give every cut's error at once (see advanced 08):
        # sum of (r - mean)^2 = sum of r^2 - (sum of r)^2 / count, for each side
        s = np.cumsum(r_sorted)
        s2 = np.cumsum(r_sorted ** 2)
        m_left = np.arange(1, m + 1)
        sse = (s2 - s ** 2 / m_left) + ((s2[-1] - s2) - (s[-1] - s) ** 2 / np.maximum(m - m_left, 1))

        valid = (x_sorted[:-1] < x_sorted[1:]) & (m_left[:-1] >= min_leaf) & (m - m_left[:-1] >= min_leaf)
        if np.any(valid):
            i = np.flatnonzero(valid)[np.argmin(sse[:-1][valid])]
            if sse[i] < best_sse:
                best = (j, (x_sorted[i] + x_sorted[i + 1]) / 2)
                best_sse = sse[i]
    return best


def grow(x, r, rows, depth, max_depth, min_leaf, leaves):
    # A small regression tree on the leftovers r. Each leaf is numbered, and the list
    # `leaves` remembers which training rows ended up in each one.
    split = None
    if depth < max_depth and rows.shape[0] >= 2 and np.ptp(r[rows]) > 0:   # ptp = max - min
        split = best_split(x[rows], r[rows], min_leaf)
    if split is None:
        leaves.append(rows)
        return {"leaf": len(leaves) - 1}
    j, threshold = split
    go_left = x[rows, j] <= threshold
    return {"feature": j, "threshold": threshold,
            "left": grow(x, r, rows[go_left], depth + 1, max_depth, min_leaf, leaves),
            "right": grow(x, r, rows[~go_left], depth + 1, max_depth, min_leaf, leaves)}


def apply(node, x):
    # The leaf number every row of x lands in. Send the whole group of rows down at once.
    if "leaf" in node:
        return np.full(x.shape[0], node["leaf"])
    go_left = x[:, node["feature"]] <= node["threshold"]
    leaf_numbers = np.zeros(x.shape[0], dtype=int)
    leaf_numbers[go_left] = apply(node["left"], x[go_left])
    leaf_numbers[~go_left] = apply(node["right"], x[~go_left])
    return leaf_numbers


def cost_function(y, f, loss):
    # squared_error: (1/2m) sum of (y - f)^2        log_loss: (1/m) sum of log(1 + e^f) - y f
    m = y.shape[0]
    if loss == "squared_error":
        return 1/(2*m) * np.sum((y - f) ** 2)
    return 1/m * np.sum(np.logaddexp(0, f) - y * f)


def gradient_boosting(x, y, loss="squared_error", number_of_trees=100, alpha=0.1, max_depth=3,
                      min_samples_leaf=1):
    y = np.asarray(y, dtype=float)
    m = y.shape[0]

    # The best single number to start from: the average (squared error), or the
    # log-odds of the share of 1s (log loss)
    if loss == "squared_error":
        f_0 = np.mean(y)
    else:
        f_0 = np.log(np.mean(y) / (1 - np.mean(y)))
    f = np.full(m, f_0)

    trees = []
    cost_history = []
    for t in range(number_of_trees):
        # The leftovers r = minus the slope of the loss: y - f, or y - g(f) for log loss
        if loss == "squared_error":
            p = None
            r = y - f
        else:
            p = sigmoid(f)
            r = y - p

        # Fit a small tree to the leftovers
        leaves = []
        tree = grow(x, r, np.arange(m), 0, max_depth, min_samples_leaf, leaves)

        # The best value gamma for each leaf: the average leftover (squared error), or
        # one Newton step, sum of r / sum of p (1 - p) (log loss; see README)
        gamma = np.zeros(len(leaves))
        for k in range(len(leaves)):
            rows = leaves[k]
            if loss == "squared_error":
                gamma[k] = np.mean(r[rows])
            else:
                hess = np.sum(p[rows] * (1 - p[rows]))     # the second slope in this leaf
                gamma[k] = np.sum(r[rows]) / hess if hess > 1e-150 else 0.0

        # Add a fraction alpha of this tree to every guess
        f = f + alpha * gamma[apply(tree, x)]
        trees.append((tree, gamma))
        cost_history.append(cost_function(y, f, loss))

    return {"f_0": f_0, "trees": trees, "alpha": alpha, "loss": loss, "cost_history": cost_history}


def staged_scores(model, x):
    # The model's raw score F(x) after each tree in turn (a list with one array per tree)
    f = np.full(x.shape[0], model["f_0"])
    stages = []
    for tree, gamma in model["trees"]:
        f = f + model["alpha"] * gamma[apply(tree, x)]
        stages.append(f)
    return stages


def predict(model, x):
    # Numbers for squared error; 0/1 for log loss (F > 0 means a chance above 0.5)
    f = staged_scores(model, x)[-1]
    if model["loss"] == "squared_error":
        return f
    return (f > 0).astype(int)


def predict_proba(model, x):
    # For log loss: the chance of class 0 and class 1 for each example
    p = sigmoid(staged_scores(model, x)[-1])
    return np.column_stack([1 - p, p])


if __name__ == "__main__":
    main()
