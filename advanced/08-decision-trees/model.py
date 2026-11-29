import numpy as np


def main():
    # Load our data set (the animals from beginner lesson 09)
    # each row is one animal: [weight in kg, ear length in cm]
    x_train = np.array([[4.0, 5.0],
                        [6.0, 9.0],
                        [7.0, 10.0],
                        [5.0, 13.0],
                        [33.0, 7.0],
                        [25.0, 8.0]])   #features
    y_train = np.array([0, 0, 0, 1, 1, 1])   #target value: 0 = cat, 1 = dog

    # some tree settings
    # criterion is how "mixed up" is measured: "gini", "entropy", or "squared_error" for numbers
    criterion = "gini"
    max_depth = 2

    # build the tree
    tree = build_tree(x_train, y_train, criterion, max_depth)

    print_tree(tree["root"], ["weight", "ear length"], "    ")
    print(f"feature importances [weight, ear length]: {np.round(tree['feature_importances'], 4)}")
    print(f"a 6 kg animal with 12 cm ears is class {predict(tree, np.array([[6.0, 12.0]]))[0]}")


def impurity(counts, criterion):
    # How mixed up a group is, from its class counts (one row of counts per group).
    # p = the share of each class in the group.
    total = np.sum(counts, axis=-1, keepdims=True)
    p = counts / np.maximum(total, 1)
    if criterion == "gini":
        # Gini: the chance that two random picks from the group are different classes
        return 1 - np.sum(p ** 2, axis=-1)
    # Entropy, in bits: -sum p log2 p (with 0 log 0 taken as 0)
    log_p = np.log2(np.where(p > 0, p, 1))
    return -np.sum(p * log_p, axis=-1)


def best_split(x, y, criterion, n_classes, min_leaf):
    # Try every feature and every threshold between two neighbouring values, and return
    # (feature, threshold, weighted impurity of the two sides) of the best, or None.
    m = x.shape[0]
    best = None
    for j in range(x.shape[1]):
        order = np.argsort(x[:, j], kind="stable")
        x_sorted = x[order, j]
        y_sorted = y[order]
        m_left = np.arange(1, m + 1)                 # a cut after position i leaves i + 1 on the left

        # The beginner lesson recounted both sides for every cut. Here running totals
        # (cumulative sums) give the counts for every cut in one go.
        if criterion == "squared_error":
            s = np.cumsum(y_sorted)
            s2 = np.cumsum(y_sorted ** 2)
            # sum of (y - mean)^2 = sum of y^2 - (sum of y)^2 / count, for every left side...
            sse_left = s2 - s ** 2 / m_left
            # ...and for every right side (what is left of the totals)
            sse_right = (s2[-1] - s2) - (s[-1] - s) ** 2 / np.maximum(m - m_left, 1)
            score = (sse_left + sse_right) / m
        else:
            # np.eye(n_classes)[y_sorted] turns each label into a row like [0, 1, 0];
            # adding them up row by row gives the class counts on the left of every cut
            left = np.cumsum(np.eye(n_classes)[y_sorted], axis=0)
            right = left[-1] - left
            score = (m_left * impurity(left, criterion) + (m - m_left) * impurity(right, criterion)) / m

        # Only cut between different values, keeping at least min_leaf examples on each side
        valid = (x_sorted[:-1] < x_sorted[1:]) & (m_left[:-1] >= min_leaf) & (m - m_left[:-1] >= min_leaf)
        if not np.any(valid):
            continue
        i = np.flatnonzero(valid)[np.argmin(score[:-1][valid])]
        if best is None or score[i] < best[2]:
            best = (j, (x_sorted[i] + x_sorted[i + 1]) / 2, score[i])   # threshold halfway

    return best


def grow(x, y, depth, settings, importances, m_total):
    # Build one node, and (unless it is a leaf) the two smaller trees under it
    criterion, max_depth, min_samples_split, min_samples_leaf, n_classes = settings
    if criterion == "squared_error":
        value = np.array([np.mean(y)])               # a leaf predicts the average
        node_impurity = np.var(y)
    else:
        counts = np.bincount(y, minlength=n_classes)
        value = counts / y.shape[0]                  # a leaf predicts the class shares
        node_impurity = impurity(counts, criterion)
    node = {"value": value}

    # Stop: deep enough, too few examples, or already pure
    if depth >= max_depth or y.shape[0] < min_samples_split or node_impurity <= 1e-12:
        return node

    split = best_split(x, y, criterion, n_classes, min_samples_leaf)
    if split is None:
        return node
    j, threshold, child_impurity = split

    # Importance of feature j: how much this question cut impurity, weighted by the
    # share of all training examples that reach this node
    importances[j] += y.shape[0] / m_total * (node_impurity - child_impurity)

    go_left = x[:, j] <= threshold
    node["feature"] = j
    node["threshold"] = threshold
    node["left"] = grow(x[go_left], y[go_left], depth + 1, settings, importances, m_total)
    node["right"] = grow(x[~go_left], y[~go_left], depth + 1, settings, importances, m_total)
    return node


def build_tree(x, y, criterion="gini", max_depth=None, min_samples_split=2, min_samples_leaf=1):
    if max_depth is None:
        max_depth = np.inf
    classes = None
    n_classes = None
    if criterion != "squared_error":
        # Store labels as 0, 1, 2, ... so they can be counted with bincount
        classes, y = np.unique(y, return_inverse=True)
        n_classes = classes.shape[0]

    importances = np.zeros(x.shape[1])
    settings = (criterion, max_depth, min_samples_split, min_samples_leaf, n_classes)
    root = grow(x, y, 0, settings, importances, y.shape[0])

    # Scale the importances so they add up to 1
    if np.sum(importances) > 0:
        importances = importances / np.sum(importances)

    return {"root": root, "classes": classes, "criterion": criterion,
            "feature_importances": importances}


def leaf_value(node, x_i):
    # Follow the answers down from this node until we reach a leaf
    while "feature" in node:
        if x_i[node["feature"]] <= node["threshold"]:
            node = node["left"]
        else:
            node = node["right"]
    return node["value"]


def predict_proba(tree, x):
    # The leaf's class shares (or average) for every example
    values = []
    for i in range(x.shape[0]):
        values.append(leaf_value(tree["root"], x[i]))
    return np.array(values)


def predict(tree, x):
    values = predict_proba(tree, x)
    if tree["criterion"] == "squared_error":
        return values[:, 0]
    return tree["classes"][np.argmax(values, axis=1)]   # the most common class in the leaf


def count_leaves(node):
    if "feature" not in node:
        return 1
    return count_leaves(node["left"]) + count_leaves(node["right"])


def print_tree(node, feature_names, indent):
    # Each question, with its two answers indented underneath
    if "feature" not in node:
        print(f"{indent}-> {np.round(node['value'], 3)}")
        return
    print(f"{indent}is {feature_names[node['feature']]} <= {node['threshold']}?")
    print_tree(node["left"], feature_names, indent + "    ")
    print_tree(node["right"], feature_names, indent + "    ")


if __name__ == "__main__":
    main()
