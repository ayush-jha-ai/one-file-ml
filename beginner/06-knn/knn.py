import numpy as np


def main():
    # Load our data set
    # each row is one fruit: [width in cm, height in cm]
    x_train = np.array([[7.0, 7.0],
                        [7.5, 7.2],
                        [6.8, 6.5],
                        [5.5, 8.5],
                        [6.0, 9.0],
                        [5.0, 8.1]])   #features
    y_train = np.array([0, 0, 0, 1, 1, 1])   #target value: 0 = apple, 1 = lemon

    # the new fruit we want to name
    x_new = np.array([6.2, 7.9])

    # some k-NN settings
    # k is how many of the closest fruits get a vote
    k = 3

    # run k-NN
    prediction, nearest, distances = knn_predict(x_train, y_train, x_new, k)

    names = ["apple", "lemon"]
    print(f"the {k} closest fruits are numbers {nearest}, at distances {np.round(distances[nearest], 2)}")
    print(f"prediction for the new fruit: {names[prediction]}")


def distance(a, b):
    # Number of features
    n = a.shape[0]
    total = 0

    # Straight-line distance: square each difference, add them up, take the square root
    for j in range(n):
        total += (a[j] - b[j]) ** 2

    return np.sqrt(total)


def find_nearest(x, x_new, k):
    # Number of training examples
    m = x.shape[0]

    # How far is the new example from every training example?
    distances = np.zeros(m)
    for i in range(m):
        distances[i] = distance(x[i], x_new)

    # np.argsort lists the positions from the smallest distance to the largest;
    # we keep the first k of them
    order = np.argsort(distances, kind="stable")
    nearest = order[:k]

    return nearest, distances   # positions of the k closest examples, and every distance


def majority_vote(labels):
    # Count the votes for each label
    counts = {}
    for label in labels:
        if label in counts:
            counts[label] += 1
        else:
            counts[label] = 1

    # The label with the most votes wins (a tie goes to the smaller label)
    winner = None
    for label in sorted(counts):
        if winner is None or counts[label] > counts[winner]:
            winner = label

    return winner


def knn_predict(x, y, x_new, k):
    # Find the k closest training examples, then let their labels vote
    nearest, distances = find_nearest(x, x_new, k)

    votes = []
    for i in nearest:
        votes.append(y[i])

    prediction = majority_vote(votes)

    return prediction, nearest, distances   # the winning label, who voted, and all distances


if __name__ == "__main__":
    main()
