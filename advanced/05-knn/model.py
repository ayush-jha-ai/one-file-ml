import numpy as np


def main():
    # Load our data set (the fruits from beginner lesson 06)
    # each row is one fruit: [width in cm, height in cm]
    x_train = np.array([[7.0, 7.0],
                        [7.5, 7.2],
                        [6.8, 6.5],
                        [5.5, 8.5],
                        [6.0, 9.0],
                        [5.0, 8.1]])   #features
    y_train = np.array([0, 0, 0, 1, 1, 1])   #target value: 0 = apple, 1 = lemon

    # three new fruits to name, all at once
    x_new = np.array([[6.2, 7.9],
                      [6.5, 7.2],
                      [5.0, 7.0]])

    # some k-NN settings
    k = 3

    # run k-NN
    shares, classes = vote_shares(x_train, y_train, x_new, k)
    predictions = knn_classify(x_train, y_train, x_new, k)

    print(f"share of the {k} nearest votes for [apple, lemon]:\n{np.round(shares, 3)}")
    print(f"predictions (0 = apple, 1 = lemon): {predictions}")
    print(f"leave-one-out error with k = {k}: {leave_one_out_error(x_train, y_train, k):.3f}")


def pairwise_sq_distances(a, b):
    # Squared distance from every row of a to every row of b, shape (rows of a, rows of b).
    # The beginner version looped over pairs. Expanding the square,
    #   ||p - q||^2 = ||p||^2 + ||q||^2 - 2 p . q,
    # turns every cross term p . q into ONE matrix product, a @ b.T.
    a_sq = np.sum(a ** 2, axis=1)[:, None]    # [:, None] makes it a column, so it adds across rows
    b_sq = np.sum(b ** 2, axis=1)[None, :]    # [None, :] makes it a row, so it adds down columns
    sq = a_sq + b_sq - 2 * a @ b.T

    # Rounding can make a distance of 0 come out as a tiny negative number; clip it to 0
    return np.maximum(sq, 0.0)


def find_nearest(x_train, x_query, k, exclude_self=False):
    # For each query row: the positions of its k nearest training rows (nearest first)
    # and their distances.
    sq = pairwise_sq_distances(x_query, x_train)

    # Leave-one-out: when the queries ARE the training rows, stop each row counting
    # itself as a neighbour by making its distance to itself infinite
    if exclude_self:
        np.fill_diagonal(sq, np.inf)

    # argsort sorts each row by distance; "stable" keeps training order when two
    # distances are equal, so ties are always broken the same way
    nearest = np.argsort(sq, axis=1, kind="stable")[:, :k]
    distances = np.sqrt(np.take_along_axis(sq, nearest, axis=1))

    return nearest, distances   # both shape (number of queries, k)


def vote_shares(x_train, y_train, x_query, k, exclude_self=False):
    # The share of the k nearest neighbours in each class: an estimate of P(class | x)
    nearest, distances = find_nearest(x_train, x_query, k, exclude_self)

    # np.unique gives the class names in order, and each label as 0, 1, 2, ...
    classes, label_index = np.unique(y_train, return_inverse=True)
    votes = label_index[nearest]                  # the label of every neighbour

    # Count the votes for each class, for each query
    shares = np.zeros((x_query.shape[0], classes.shape[0]))
    for c in range(classes.shape[0]):
        shares[:, c] = np.sum(votes == c, axis=1)
    # Divide by k (rather than multiply by 1/k): 3/7 and 3 * (1/7) can differ in the
    # last binary digit, and dividing gives exactly the numbers scikit-learn gives
    shares /= k

    return shares, classes


def knn_classify(x_train, y_train, x_query, k, exclude_self=False):
    # The class with the biggest share wins. argmax returns the FIRST biggest, so a
    # tied vote goes to the smaller class label (scikit-learn does the same).
    shares, classes = vote_shares(x_train, y_train, x_query, k, exclude_self)
    return classes[np.argmax(shares, axis=1)]


def knn_regress(x_train, y_train, x_query, k, exclude_self=False):
    # For numbers instead of classes: the average target of the k nearest neighbours
    nearest, distances = find_nearest(x_train, x_query, k, exclude_self)
    return np.mean(y_train[nearest], axis=1)


def leave_one_out_error(x, y, k, task="classify"):
    # Predict each training example from all the others, then measure how wrong we were.
    # This is a fair test on unseen data without setting any data aside.
    if task == "regress":
        predictions = knn_regress(x, y, x, k, exclude_self=True)
        return np.mean((predictions - y) ** 2)
    predictions = knn_classify(x, y, x, k, exclude_self=True)
    return np.mean(predictions != y)


if __name__ == "__main__":
    main()
