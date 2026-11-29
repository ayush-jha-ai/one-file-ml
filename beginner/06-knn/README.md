# 06 · k-nearest neighbours

Name a new thing by looking at the things most like it that you have already seen: if the three fruits closest in size to a new fruit are mostly lemons, it is probably a lemon.

![Six fruits plotted by width and height: three apples (orange dots) at the bottom right, three lemons (blue dots) at the top left, and a new fruit (a star). Lines join the star to its closest fruits as k grows from 1 to 6, and the star changes colour to show the vote.](demo.gif)

## Run it

```bash
python knn.py
```

It prints:

```
the 3 closest fruits are numbers [3 4 0], at distances [0.92 1.12 1.2 ]
prediction for the new fruit: lemon
```

Python counts from 0, so fruit number 3 is the fourth row of the data. Fruits 3 and 4 are lemons and fruit 0 is an apple: two votes to one, so the answer is "lemon".

## The maths, one piece at a time

This model has no weights and no gradient descent. It keeps all the examples and looks at them every time it makes a guess.

### 1. Our data

Six fruits, each with two features: width and height in cm. The label $y$ is 0 for an apple and 1 for a lemon.

In the code: [line 7](knn.py#L7) starts the measurements, `x_train = np.array([[7.0, 7.0],`, [line 13](knn.py#L13) holds the labels, `y_train`, and [line 16](knn.py#L16) is the new fruit, `x_new = np.array([6.2, 7.9])`.

### 2. How far apart are two fruits?

Picture each fruit as a dot on a graph, with width across and height up. The distance between two dots is the length of a straight line between them. Pythagoras' theorem gives it: square the difference in each feature, add them up, and take the square root.

$$d(\mathbf{a}, \mathbf{b}) = \sqrt{\sum_{j=1}^{n} (a_j - b_j)^2}$$

For two features this is $\sqrt{(a_1 - b_1)^2 + (a_2 - b_2)^2}$: the same as finding the long side of a right-angled triangle.

In the code: [line 37](knn.py#L37) adds one squared difference, `total += (a[j] - b[j]) ** 2`, and [line 39](knn.py#L39) takes the square root, `return np.sqrt(total)`.

### 3. Find the k closest

Work out the distance from the new fruit to every fruit we know. Then put them in order, closest first, and keep the first $k$.

In the code: [line 53](knn.py#L53) puts the fruits in order of distance, `order = np.argsort(distances, kind="stable")`. `np.argsort` gives the positions of the fruits from closest to farthest, not the distances themselves. [Line 54](knn.py#L54) keeps the first $k$, `nearest = order[:k]`. We use $k = 3$ ([line 20](knn.py#L20), `k = 3`).

### 4. Let them vote

Each of the $k$ closest fruits votes for its own label. The label with the most votes wins.

In the code: [line 83](knn.py#L83) collects each neighbour's vote, `votes.append(y[i])`. [Line 64](knn.py#L64) counts them, `counts[label] += 1`, and [line 71](knn.py#L71) keeps the label with the most, `if winner is None or counts[label] > counts[winner]:`. If two labels have the same number of votes, the smaller label (here, apple) wins.

## Try it yourself

| Change | What you will see | Why |
|---|---|---|
| `k = 1` | lemon | Only the single closest fruit (a lemon, 0.92 cm away) votes. |
| `k = 6` | apple | Every fruit votes. It is a 3 to 3 tie, and a tie goes to the smaller label. With $k$ as big as the whole data set, the new fruit's measurements stop mattering. |
| `x_new = np.array([6.5, 7.2])` | apple | This fruit is closest to the apples. |
| `x_new = np.array([6.2, 90.0])` | lemon | A fruit 90 cm tall is nothing like anything we have seen, but the model still answers. k-nearest neighbours never says "I don't know". |

## Words to know

- **Neighbour:** one of the examples closest to the one we are asking about.
- **k:** how many neighbours get a vote.
- **Distance:** how far apart two examples are, using all their features.
- **Majority vote:** the answer with the most votes wins.
- **Lazy learning:** the model does no work while training; it only stores the examples, and does the work when asked.

## Next

Lesson 07 groups things together without any labels at all. The [advanced version](../../advanced/05-knn/) shows why "closest" stops meaning much when there are hundreds of features.
