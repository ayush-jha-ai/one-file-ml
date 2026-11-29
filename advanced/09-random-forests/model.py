import numpy as np


def main():
    # Load our data set (the animals from beginner lesson 10)
    # each row is one animal: [weight in kg, ear length in cm]
    x_train = np.array([[4.0, 5.0],
                        [6.0, 9.0],
                        [7.0, 10.0],
                        [5.0, 13.0],
                        [33.0, 7.0],
                        [25.0, 8.0]])   #features
    y_train = np.array([0, 0, 0, 1, 1, 1])   #target value: 0 = cat, 1 = dog

    # some forest settings
    number_of_trees = 101
    max_depth = 2
    seed = 0

    # build the forest
    forest = build_forest(x_train, y_train, number_of_trees, max_features=1, max_depth=max_depth, seed=seed)

    # The forest's answer is the average of the trees' class shares (soft voting)
    x_new = np.array([[6.0, 12.0]])
    print(f"forest's chances for a 6 kg animal with 12 cm ears [cat, dog]: {np.round(forest_predict_proba(forest, x_new)[0], 3)}")
    print(f"out-of-bag accuracy: {oob_score(forest):.3f}")


def gini(counts):
    # Gini impurity from class counts: 1 - sum of (share of each class)^2
    p = counts / np.maximum(np.sum(counts, axis=-1, keepdims=True), 1)
    return 1 - np.sum(p ** 2, axis=-1)


def best_split(x, y, n_classes, features, min_leaf):
    # The lowest weighted Gini over the given features only (see advanced 08 for how
    # the running totals give every cut at once). Returns (feature, threshold, score).
    m = y.shape[0]
    best = None
    for j in features:
        order = np.argsort(x[:, j], kind="stable")
        x_sorted = x[order, j]
        left = np.cumsum(np.eye(n_classes)[y[order]], axis=0)   # class counts left of each cut
        m_left = np.arange(1, m + 1)
        score = (m_left * gini(left) + (m - m_left) * gini(left[-1] - left)) / m
        valid = (x_sorted[:-1] < x_sorted[1:]) & (m_left[:-1] >= min_leaf) & (m - m_left[:-1] >= min_leaf)
        if np.any(valid):
            i = np.flatnonzero(valid)[np.argmin(score[:-1][valid])]
            if best is None or score[i] < best[2]:
                best = (j, (x_sorted[i] + x_sorted[i + 1]) / 2, score[i])
    return best


def grow(x, y, n_classes, depth, settings, rng):
    counts = np.bincount(y, minlength=n_classes)
    node = {"value": counts / y.shape[0]}            # a leaf predicts the class shares
    max_depth, max_features, min_leaf = settings
    if depth >= max_depth or gini(counts) <= 1e-12 or y.shape[0] < 2:
        return node

    # The random-forest twist: each question may only look at a fresh random
    # handful of features (max_features of them, chosen without repeats)
    features = rng.choice(x.shape[1], size=max_features, replace=False)
    split = best_split(x, y, n_classes, features, min_leaf)
    if split is None:
        return node
    j, threshold, score = split
    go_left = x[:, j] <= threshold
    node["feature"] = j
    node["threshold"] = threshold
    node["left"] = grow(x[go_left], y[go_left], n_classes, depth + 1, settings, rng)
    node["right"] = grow(x[~go_left], y[~go_left], n_classes, depth + 1, settings, rng)
    return node


def predict_tree(node, x):
    # One tree's class shares for every row. Instead of walking each row down the tree
    # on its own, send the whole group of rows down at once and split it at each question.
    if "feature" not in node:
        return np.tile(node["value"], (x.shape[0], 1))   # tile: the same row, repeated
    go_left = x[:, node["feature"]] <= node["threshold"]
    shares = np.zeros((x.shape[0], node["value"].shape[0]))
    shares[go_left] = predict_tree(node["left"], x[go_left])
    shares[~go_left] = predict_tree(node["right"], x[~go_left])
    return shares


def build_forest(x, y, number_of_trees=100, max_features="sqrt", max_depth=None, bootstrap=True,
                 min_samples_leaf=1, seed=0):
    # Labels as 0, 1, 2, ... so they can be counted
    classes, y_index = np.unique(y, return_inverse=True)
    m = x.shape[0]
    n = x.shape[1]

    # How many features each question may look at: sqrt(n) by default, or all of them
    if max_features == "sqrt":
        max_features = int(np.sqrt(n))
    elif max_features is None:
        max_features = n
    if max_depth is None:
        max_depth = np.inf
    settings = (max_depth, max(1, max_features), min_samples_leaf)

    rng = np.random.default_rng(seed)
    trees = []
    in_bag = []                                      # which rows each tree saw
    for t in range(number_of_trees):
        # A bootstrap sample: m rows picked at random WITH replacement
        if bootstrap:
            rows = rng.integers(0, m, m)
        else:
            rows = np.arange(m)
        trees.append(grow(x[rows], y_index[rows], classes.shape[0], 0, settings, rng))
        in_bag.append(np.bincount(rows, minlength=m) > 0)

    return {"trees": trees, "in_bag": np.array(in_bag), "classes": classes,
            "x_train": x, "y_index": y_index}


def forest_predict_proba(forest, x, number_of_trees=None):
    # The average of the trees' class shares (all trees, or only the first number_of_trees)
    trees = forest["trees"]
    if number_of_trees is not None:
        trees = trees[:number_of_trees]
    total = np.zeros((x.shape[0], forest["classes"].shape[0]))
    for tree in trees:
        total += predict_tree(tree, x)
    return total / len(trees)


def forest_predict(forest, x, number_of_trees=None):
    shares = forest_predict_proba(forest, x, number_of_trees)
    return forest["classes"][np.argmax(shares, axis=1)]


def oob_score(forest):
    # Out-of-bag accuracy: score each training row using only the trees that never saw it
    x = forest["x_train"]
    y_index = forest["y_index"]
    votes = np.zeros((x.shape[0], forest["classes"].shape[0]))
    for tree, seen in zip(forest["trees"], forest["in_bag"], strict=True):
        votes[~seen] += predict_tree(tree, x[~seen])

    # Rows that every tree happened to see have no out-of-bag vote, so they are skipped
    has_vote = np.sum(votes, axis=1) > 0
    return np.mean(np.argmax(votes[has_vote], axis=1) == y_index[has_vote])


if __name__ == "__main__":
    main()
