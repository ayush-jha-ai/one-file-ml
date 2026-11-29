import numpy as np


def main():
    # Load our data set
    # each row is one animal: [weight in kg, ear length in cm]
    x_train = np.array([[4.0, 5.0],
                        [6.0, 9.0],
                        [7.0, 10.0],
                        [5.0, 13.0],
                        [33.0, 7.0],
                        [25.0, 8.0]])   #features
    y_train = np.array([0, 0, 0, 1, 1, 1])   #target value: 0 = cat, 1 = dog

    # some tree settings
    # max_depth is the most questions we may ask, one after another
    max_depth = 2

    # build the tree
    tree = build_tree(x_train, y_train, 0, max_depth)

    print("the tree:")
    print_tree(tree, "    ")

    # Use the tree on a new animal
    x_new = np.array([6.0, 12.0])
    names = ["cat", "dog"]
    print(f"a 6 kg animal with 12 cm ears is a {names[predict(tree, x_new)]}")


def gini(y):
    # Number of examples in this group
    m = y.shape[0]

    # p is the share of the group that are dogs (label 1)
    count = 0
    for i in range(m):
        count += y[i]
    p = count / m

    # Gini impurity: the chance that two animals picked at random have different labels
    # (0 means the group is pure: all cats or all dogs)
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

    return left, right   # the positions of the examples on each side


def split_cost(y, left, right):
    # How mixed-up the two sides are, weighted by how many examples each side has
    m = len(left) + len(right)
    return len(left) / m * gini(y[left]) + len(right) / m * gini(y[right])


def best_split(x, y):
    # m is the number of examples, n is the number of features
    m = x.shape[0]
    n = x.shape[1]
    best_feature = None
    best_threshold = None
    best_cost = gini(y)   # a question must do better than asking nothing

    # Try every feature, and every threshold halfway between two neighbouring values
    for feature in range(n):
        values = np.sort(x[:, feature])
        for i in range(m - 1):
            if values[i] == values[i + 1]:
                continue
            threshold = (values[i] + values[i + 1]) / 2
            left, right = split(x, y, feature, threshold)
            cost = split_cost(y, left, right)
            if cost < best_cost:
                best_cost = cost
                best_feature = feature
                best_threshold = threshold

    return best_feature, best_threshold, best_cost   # the best question, and how mixed its answers are


def majority(y):
    # The most common label in the group (a tie goes to label 0)
    count = 0
    for i in range(y.shape[0]):
        count += y[i]
    if count > y.shape[0] / 2:
        return 1
    return 0


def build_tree(x, y, depth, max_depth):
    # Stop if the group is pure or we have asked enough questions: this is a leaf
    if gini(y) == 0 or depth == max_depth:
        return {"leaf": majority(y)}

    feature, threshold, cost = best_split(x, y)
    if feature is None:
        return {"leaf": majority(y)}

    # Ask the best question, then build a smaller tree inside each half
    left, right = split(x, y, feature, threshold)
    return {"feature": feature,
            "threshold": threshold,
            "left": build_tree(x[left], y[left], depth + 1, max_depth),
            "right": build_tree(x[right], y[right], depth + 1, max_depth)}


def predict(tree, x_new):
    # Follow the answers down the tree until we reach a leaf
    node = tree
    while "leaf" not in node:
        if x_new[node["feature"]] <= node["threshold"]:
            node = node["left"]
        else:
            node = node["right"]

    return node["leaf"]


def print_tree(node, indent):
    # Print each question, with its two answers indented underneath
    feature_names = ["weight", "ear length"]
    names = ["cat", "dog"]
    if "leaf" in node:
        print(f"{indent}-> {names[node['leaf']]}")
        return
    print(f"{indent}is {feature_names[node['feature']]} <= {node['threshold']}?")
    print(f"{indent}yes:")
    print_tree(node["left"], indent + "    ")
    print(f"{indent}no:")
    print_tree(node["right"], indent + "    ")


if __name__ == "__main__":
    main()
