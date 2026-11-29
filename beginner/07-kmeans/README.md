# 07 · k-means clustering

Sort things into groups without being told what the groups are, like tipping out a bag of sweets and piling up the ones that look alike.

![Six sweets plotted by width and length, and two crosses for the middles of two groups. Both crosses start in the bottom-left corner. Each round, the sweets take the colour of their closest cross, then each cross moves to the centre of its colour. After two rounds, one cross sits among the small sweets and the other among the big ones.](demo.gif)

## Run it

```bash
python kmeans.py
```

It prints:

```
each sweet's group: [0 0 0 1 1 1]
centroids found by k-means (2 groups):
    group 0: (1.1667, 1.5000)
    group 1: (5.5000, 5.6667)
```

The first three sweets (the small ones) went into group 0 and the last three (the big ones) into group 1. Nobody told the computer which sweets were small or big.

## The maths, one piece at a time

There are no labels this time, only features. This is called *unsupervised* learning.

### 1. Our data, and a first guess

Six sweets, each with a width and a length. We want $K = 2$ groups ([line 21](kmeans.py#L21), `K = 2`).

Each group has a *centroid*: a point in its middle, written $\boldsymbol{\mu}_k$ for group $k$. We have to start them somewhere, so we start them at the first two sweets ([line 16](kmeans.py#L16), `initial_centroids = np.array([[1.0, 1.0],`). Both are small sweets, which is a poor start, on purpose.

### 2. Step 1: give each sweet to its closest centroid

For each sweet, measure the distance to every centroid (as in lesson 06) and pick the closest. We call the chosen group $c^{(i)}$:

$$c^{(i)} = \text{the } k \text{ that makes } \left\lVert \mathbf{x}^{(i)} - \boldsymbol{\mu}_k \right\rVert^2 \text{ smallest}$$

$\lVert \cdot \rVert^2$ means "squared distance". We skip the square root here: whichever centroid is closest is still closest.

In the code: [line 40](kmeans.py#L40) adds up the squared differences, `total += (a[j] - b[j]) ** 2`. [Line 57](kmeans.py#L57) checks for a closer centroid, `if d < best_distance:`, and [line 59](kmeans.py#L59) records it, `idx[i] = k`.

### 3. Step 2: move each centroid to the middle of its group

Each centroid moves to the average position of the sweets in its group:

$$\boldsymbol{\mu}_k = \frac{1}{\text{number of sweets in group } k} \sum_{\text{sweets } i \text{ in group } k} \mathbf{x}^{(i)}$$

In the code: [line 75](kmeans.py#L75) adds up the group's positions, `centroids[k] += x[i]`, and [line 77](kmeans.py#L77) divides by how many there are, `centroids[k] *= 1/count`.

### 4. Repeat

Do step 1, then step 2, again and again ([line 103](kmeans.py#L103), `idx = assign_clusters(x, centroids)`, and [line 106](kmeans.py#L106), `centroids = move_centroids(x, idx, K)`). We allow up to 10 rounds ([line 22](kmeans.py#L22), `max_iters = 10`). Here the groups stop changing after 2 rounds.

### 5. The cost

The cost is the average squared distance from each sweet to its own centroid:

$$J = \frac{1}{m} \sum_{i=1}^{m} \left\lVert \mathbf{x}^{(i)} - \boldsymbol{\mu}_{c^{(i)}} \right\rVert^2$$

Both steps can only make this smaller. Step 1 gives each sweet the closest centroid it can have. Step 2 puts each centroid where its group is closest to it. So the cost never goes up. Here it falls from 3.90 after round 1 to 0.31 after round 2, then stays there.

In the code: [line 89](kmeans.py#L89), `cost += squared_distance(x[i], centroids[idx[i]])`.

## Try it yourself

| Change | What you will see | Why |
|---|---|---|
| `K = 3` and a third starting centroid: `initial_centroids = x_train[:3]` | The small sweets split into two groups, the big sweets stay as one | k-means always makes exactly $K$ groups, whether or not the data really has that many. |
| `initial_centroids = np.array([[5.0, 6.0], [6.0, 6.0]])` | The same two groups as before | Starting both centroids among the big sweets still works for this data. On harder data, a bad start can leave the groups stuck in a poor answer, so people run k-means several times. |
| `max_iters = 1` | Group 1's centroid at (4.5000, 4.7500) | After one round, the big sweets' centroid still has a small sweet in its group. |

## Words to know

- **Cluster:** a group of examples that are close together.
- **Centroid ($\boldsymbol{\mu}_k$):** the middle of a cluster, the average position of its examples.
- **Unsupervised learning:** learning from examples that have no labels.
- **Assign:** give each example to its closest centroid.
- **K:** how many clusters we ask for.

## Next

Lesson 08 finds the single most useful direction to look at data from. The [advanced version](../../advanced/06-kmeans/) covers smarter starting centroids (k-means++) and data where k-means fails.
