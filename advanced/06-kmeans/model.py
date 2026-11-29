import numpy as np


def main():
    # Load our data set (the sweets from beginner lesson 07, plus three middle-sized ones)
    # each row is one sweet: [width in cm, length in cm]
    x_train = np.array([[1.0, 1.0],
                        [1.5, 2.0],
                        [1.0, 1.5],
                        [5.0, 6.0],
                        [5.5, 5.0],
                        [6.0, 6.0],
                        [3.0, 9.0],
                        [3.5, 8.5],
                        [2.5, 9.5]])   #features

    # some k-means settings
    # K is how many groups; k-means++ picks spread-out starting centroids at random,
    # so we try several seeds and keep the best result
    K = 3
    n_init = 10

    # run k-means
    centroids, idx, cost_history, centroids_history = best_of_several_runs(x_train, K, n_init)

    print(f"each sweet's group: {idx}")
    print(f"centroids found by k-means:\n{np.round(centroids, 4)}")
    print(f"cost (sum of squared distances to own centroid) after each round: {np.round(cost_history, 4)}")


def squared_distances(x, centroids):
    # Squared distance from every example to every centroid, shape (m, K).
    # x[:, None, :] has shape (m, 1, n) and centroids[None, :, :] has shape (1, K, n);
    # subtracting them makes every (example, centroid) pair at once (broadcasting).
    return np.sum((x[:, None, :] - centroids[None, :, :]) ** 2, axis=2)


def cost_function(x, idx, centroids):
    # J = sum over examples of the squared distance to their own centroid (scikit-learn
    # calls this the "inertia"). centroids[idx] lines up each example with its centroid.
    return np.sum((x - centroids[idx]) ** 2)


def kmeans_plus_plus_probabilities(x, centroids):
    # D(x) = distance from x to its nearest centroid chosen so far.
    # The chance of picking x next is D(x)^2 / (sum of all D^2): far points are likely.
    d_sq = np.min(squared_distances(x, centroids), axis=1)
    return d_sq / np.sum(d_sq)


def kmeans_plus_plus(x, K, rng):
    # First centroid: a random example. Each further one: an example picked with the
    # D^2 chances above, so the starting centroids are spread out.
    m = x.shape[0]
    centroids = x[[rng.integers(m)]]
    for k in range(1, K):
        i = rng.choice(m, p=kmeans_plus_plus_probabilities(x, centroids))
        centroids = np.vstack([centroids, x[i]])     # vstack: add a row to the bottom
    return centroids


def assign_clusters(x, centroids):
    # Step 1: idx[i] = the number of the closest centroid to example i
    return np.argmin(squared_distances(x, centroids), axis=1)


def move_centroids(x, idx, centroids):
    # Step 2: each centroid moves to the average of the examples in its group
    K = centroids.shape[0]
    new_centroids = centroids.copy()
    for k in range(K):
        in_group = idx == k                          # True for the examples in group k
        if np.any(in_group):
            new_centroids[k] = np.mean(x[in_group], axis=0)

    # A group can end up empty. Then its centroid jumps to the example that is
    # currently farthest from its own centroid, so K groups always survive.
    counts = np.bincount(idx, minlength=K)           # how many examples in each group
    idx = idx.copy()
    for k in range(K):
        if counts[k] == 0:
            far = np.argmax(np.sum((x - new_centroids[idx]) ** 2, axis=1))
            new_centroids[k] = x[far]
            idx[far] = k

    return new_centroids


def run_kmeans(x, K, init="k-means++", seed=0, max_iters=300, tol=0.0):
    # init: "k-means++", "random" (K different examples), or an array of starting centroids
    rng = np.random.default_rng(seed)
    if isinstance(init, str) and init == "random":
        centroids = x[rng.choice(x.shape[0], K, replace=False)]
    elif isinstance(init, str):
        centroids = kmeans_plus_plus(x, K, rng)
    else:
        centroids = np.array(init, dtype=float)

    # Lists to store the cost and the centroids, starting with the first assignment
    idx = assign_clusters(x, centroids)
    cost_history = [cost_function(x, idx, centroids)]
    centroids_history = [centroids.copy()]

    for i in range(max_iters):
        new_centroids = move_centroids(x, idx, centroids)
        new_idx = assign_clusters(x, new_centroids)

        # Stop when no example changes group (or the centroids hardly move)
        shift = np.sum((new_centroids - centroids) ** 2)
        converged = np.array_equal(new_idx, idx) or shift <= tol
        centroids = new_centroids
        idx = new_idx

        # Save the cost and the centroids after this round
        cost_history.append(cost_function(x, idx, centroids))
        centroids_history.append(centroids.copy())
        if converged:
            break

    return centroids, idx, cost_history, centroids_history   # final centroids, groups, history


def best_of_several_runs(x, K, n_init=10, init="k-means++", seed=0):
    # Run k-means from n_init different random starts, and keep the run with the lowest cost
    best_run = None
    for r in range(n_init):
        run = run_kmeans(x, K, init=init, seed=seed + r)
        final_cost = run[2][-1]
        if best_run is None or final_cost < best_run[2][-1]:
            best_run = run

    return best_run   # (centroids, idx, cost_history, centroids_history) of the best run


if __name__ == "__main__":
    main()
