import numpy as np


def main():
    # Load our data set (the same animals as lesson 09)
    # each row is one animal: [weight in kg, ear length in cm]
    x_train = np.array([[4.0, 5.0],
                        [6.0, 9.0],
                        [7.0, 10.0],
                        [5.0, 13.0],
                        [33.0, 7.0],
                        [25.0, 8.0]])   #features
    y_train = np.array([0, 0, 0, 1, 1, 1])   #target value: 0 = cat, 1 = dog

    # the new animal we want to name
    x_new = np.array([6.0, 12.0])

    # some forest settings
    # number_of_trees is how many trees vote; max_depth is how many questions each may ask
    # seed fixes the random choices, so every run gives the same forest
    number_of_trees = 7
    max_depth = 2
    seed = 0

    # build the forest
    rng = np.random.default_rng(seed)
    forest = build_forest(x_train, y_train, number_of_trees, max_depth, rng)

    # let every tree vote on the new animal
    prediction, votes = forest_predict(forest, x_new)

    names = ["cat", "dog"]
    print(f"votes from the {number_of_trees} trees (0 = cat, 1 = dog): {votes}")
    print(f"the forest says a 6 kg animal with 12 cm ears is a {names[prediction]}")


def gini(y):
    # Number of examples in this group
    m = y.shape[0]

    # p is the share of the group that are dogs (label 1)
    count = 0
    for i in range(m):
        count += y[i]
    p = count / m

    # Gini impurity: the chance that two animals picked at random have different labels
    return 1 - p ** 2 - (1 - p) ** 2


def split(x, y, feature, threshold):
    # Send every example left (value <= threshold) or right (value > threshold)
    left = []
    right = []
    for i in range(x.shape[0]):
        if x[i, feature] <= threshold:
            left.append(i)
        else:
            right.append(i)

    return left, right


def split_cost(y, left, right):
    # How mixed-up the two sides are, weighted by how many examples each side has
    m = len(left) + len(right)
    return len(left) / m * gini(y[left]) + len(right) / m * gini(y[right])


def best_split(x, y, feature):
    # Number of examples
    m = x.shape[0]
    best_threshold = None
    best_cost = gini(y)

    # Try every threshold for this one feature
    values = np.sort(x[:, feature])
    for i in range(m - 1):
        if values[i] == values[i + 1]:
            continue
        threshold = (values[i] + values[i + 1]) / 2
        left, right = split(x, y, feature, threshold)
        cost = split_cost(y, left, right)
        if cost < best_cost:
            best_cost = cost
            best_threshold = threshold

    return best_threshold


def majority(y):
    # The most common label in the group (a tie goes to label 0)
    count = 0
    for i in range(y.shape[0]):
        count += y[i]
    if count > y.shape[0] / 2:
        return 1
    return 0


def build_tree(x, y, depth, max_depth, rng):
    # Stop if the group is pure or we have asked enough questions
    if gini(y) == 0 or depth == max_depth:
        return {"leaf": majority(y)}

    # The forest's trick: each question may only use ONE feature, picked at random
    feature = rng.integers(x.shape[1])
    threshold = best_split(x, y, feature)
    if threshold is None:
        return {"leaf": majority(y)}

    left, right = split(x, y, feature, threshold)
    return {"feature": feature,
            "threshold": threshold,
            "left": build_tree(x[left], y[left], depth + 1, max_depth, rng),
            "right": build_tree(x[right], y[right], depth + 1, max_depth, rng)}


def predict(tree, x_new):
    # Follow the answers down the tree until we reach a leaf
    node = tree
    while "leaf" not in node:
        if x_new[node["feature"]] <= node["threshold"]:
            node = node["left"]
        else:
            node = node["right"]

    return node["leaf"]


def bootstrap_sample(x, y, rng):
    # Pick m examples at random, allowing the same one to be picked more than once
    m = x.shape[0]
    rows = rng.integers(0, m, m)
    return x[rows], y[rows]


def build_forest(x, y, number_of_trees, max_depth, rng):
    # Each tree learns from its own random copy of the data
    forest = []
    for t in range(number_of_trees):
        x_sample, y_sample = bootstrap_sample(x, y, rng)
        tree = build_tree(x_sample, y_sample, 0, max_depth, rng)
        forest.append(tree)

    return forest


def forest_predict(forest, x_new):
    # Every tree votes, and the most common answer wins
    votes = []
    for tree in forest:
        votes.append(predict(tree, x_new))

    prediction = majority(np.array(votes))

    return prediction, votes   # the winning label, and every tree's vote


if __name__ == "__main__":
    main()
