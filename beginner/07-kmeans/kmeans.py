import numpy as np


def main():
    # Load our data set (no labels this time: we only have the sweets' sizes)
    # each row is one sweet: [width in cm, length in cm]
    x_train = np.array([[1.0, 1.0],
                        [1.5, 2.0],
                        [1.0, 1.5],
                        [5.0, 6.0],
                        [5.5, 5.0],
                        [6.0, 6.0]])   #features

    # initialize the centroids
    # a centroid is the middle of a group; we start with two guesses
    initial_centroids = np.array([[1.0, 1.0],
                                  [1.5, 2.0]])

    # some k-means settings
    # K is how many groups we want, max_iters is the most rounds we will run
    K = 2
    max_iters = 10

    # run k-means
    centroids, idx, cost_history, centroids_history = run_kmeans(x_train, initial_centroids, max_iters)

    print(f"each sweet's group: {idx}")
    print(f"centroids found by k-means ({K} groups):")
    for k in range(K):
        print(f"    group {k}: ({centroids[k, 0]:.4f}, {centroids[k, 1]:.4f})")


def squared_distance(a, b):
    # Number of features
    n = a.shape[0]
    total = 0

    # Square each difference and add them up
    for j in range(n):
        total += (a[j] - b[j]) ** 2

    return total


def assign_clusters(x, centroids):
    # m is the number of examples, K is the number of centroids
    m = x.shape[0]
    K = centroids.shape[0]

    # idx[i] will hold the number of the closest centroid to example i
    idx = np.zeros(m, dtype=int)

    for i in range(m):
        best_distance = squared_distance(x[i], centroids[0])
        for k in range(1, K):
            d = squared_distance(x[i], centroids[k])
            if d < best_distance:
                best_distance = d
                idx[i] = k

    return idx


def move_centroids(x, idx, K):
    # m is the number of examples, n is the number of features
    m = x.shape[0]
    n = x.shape[1]
    centroids = np.zeros((K, n))

    # Each centroid moves to the average position of the examples in its group
    for k in range(K):
        count = 0
        for i in range(m):
            if idx[i] == k:
                centroids[k] += x[i]
                count += 1
        centroids[k] *= 1/count

    return centroids


def cost_function(x, idx, centroids):
    # Number of examples
    m = x.shape[0]
    cost = 0

    # Average squared distance from each example to its own centroid
    for i in range(m):
        cost += squared_distance(x[i], centroids[idx[i]])

    return 1/m * cost


def run_kmeans(x, initial_centroids, max_iters):
    # Lists to store the cost and the centroids after each round
    cost_history = []
    centroids_history = [initial_centroids.copy()]
    centroids = initial_centroids.copy()
    K = initial_centroids.shape[0]

    for i in range(max_iters):
        # Step 1: give every example to its closest centroid
        idx = assign_clusters(x, centroids)

        # Step 2: move every centroid to the middle of its group
        centroids = move_centroids(x, idx, K)

        # Save the cost and the centroids after this round
        cost_history.append(cost_function(x, idx, centroids))
        centroids_history.append(centroids.copy())

    return centroids, idx, cost_history, centroids_history   # final centroids, groups, and history


if __name__ == "__main__":
    main()
