# 09 · Decision trees

Guess the answer by asking a short list of yes-or-no questions, like the game 20 Questions: "Is it heavier than 16 kg?" "Are its ears longer than 11.5 cm?"

![Six animals plotted by weight and ear length: three cats (blue) and three dogs (orange). With 0 questions the whole picture is one colour. With 1 question ("heavier than 16 kg?") the right side turns orange. With 2 questions, a strip at the top left for long ears also turns orange, catching the small long-eared dog.](demo.gif)

## Run it

```bash
python decision_tree.py
```

It prints:

```
the tree:
    is weight <= 16.0?
    yes:
        is ear length <= 11.5?
        yes:
            -> cat
        no:
            -> dog
    no:
        -> dog
a 6 kg animal with 12 cm ears is a dog
```

## The maths, one piece at a time

### 1. Our data

Six animals with two features, weight and ear length, and a label: 0 for cat, 1 for dog ([line 7](decision_tree.py#L7), `x_train = np.array([[4.0, 5.0],`, and [line 13](decision_tree.py#L13), `y_train`). One of the dogs is small (5 kg) with long ears (13 cm). Weight alone cannot sort it out.

### 2. How mixed up is a group?

A good question splits the animals into groups that are each all cats or all dogs. We need a number for how mixed up a group is.

Let $p$ be the share of the group that are dogs. Imagine picking two animals from the group at random (putting the first back before picking again). The *Gini impurity* is the chance that they are different:

$$G = 1 - p^2 - (1 - p)^2$$

Here $p^2$ is the chance both are dogs and $(1-p)^2$ is the chance both are cats. Whatever is left over is the chance they are different.

- All dogs ($p = 1$) or all cats ($p = 0$): $G = 0$. The group is *pure*.
- Half and half ($p = 0.5$): $G = 1 - 0.25 - 0.25 = 0.5$, as mixed as it gets.

In the code: [line 38](decision_tree.py#L38) counts the dogs, `count += y[i]`, [line 39](decision_tree.py#L39) turns that into a share, `p = count / m`, and [line 43](decision_tree.py#L43) works out $G$, `return 1 - p ** 2 - (1 - p) ** 2`.

### 3. How good is a question?

A question like "is weight $\le 16$?" sends each animal left (yes) or right (no) ([line 51](decision_tree.py#L51), `if x[i, feature] <= threshold:`). We score the question by how mixed up the two sides are, giving bigger sides more say:

$$\text{cost} = \frac{m_{\text{left}}}{m} G_{\text{left}} + \frac{m_{\text{right}}}{m} G_{\text{right}}$$

For "weight $\le 16$?": the left side has 4 animals (3 cats and the small dog), so $G = 1 - 0.25^2 - 0.75^2 = 0.375$. The right side has 2 dogs, so $G = 0$. The cost is $\frac{4}{6} \times 0.375 + \frac{2}{6} \times 0 = 0.25$, down from 0.5 before asking.

In the code: [line 62](decision_tree.py#L62), `return len(left) / m * gini(y[left]) + len(right) / m * gini(y[right])`.

### 4. Find the best question

Try every feature, and for each one, every threshold halfway between two neighbouring values. Keep the question with the lowest cost.

In the code: [line 79](decision_tree.py#L79) puts the threshold halfway, `threshold = (values[i] + values[i + 1]) / 2`, and [line 82](decision_tree.py#L82) keeps the best so far, `if cost < best_cost:`.

### 5. Ask again inside each half

After the first question, each side is a smaller group of animals. We build a smaller tree for each side, in exactly the same way. This is why the tree has branches. Calling the same function from inside itself is called *recursion*.

We stop when a group is pure, or when we have asked `max_depth` questions in a row ([line 102](decision_tree.py#L102), `if gini(y) == 0 or depth == max_depth:`). Then that group becomes a *leaf*, which answers with its most common label.

In the code: [line 113](decision_tree.py#L113) builds the left side's smaller tree, `"left": build_tree(x[left], y[left], depth + 1, max_depth),`.

### 6. Using the tree

To guess for a new animal, start at the top and follow the answers until you reach a leaf ([line 121](decision_tree.py#L121), `if x_new[node["feature"]] <= node["threshold"]:`). A 6 kg animal with 12 cm ears: not heavier than 16 kg (go left), but ears longer than 11.5 cm (go right), so: dog.

## Try it yourself

| Change | What you will see | Why |
|---|---|---|
| `max_depth = 1` | One question only: "is weight <= 16.0?" | The small long-eared dog is now called a cat. 5 out of 6 animals are right. |
| `max_depth = 0` | `-> cat` for every animal | No questions at all. It is a 3 to 3 tie, and a tie goes to cat. |
| `x_new = np.array([20.0, 13.0])` | dog | Heavier than 16 kg, so the tree never asks about ears. |

## Words to know

- **Node:** one question in the tree.
- **Leaf:** the end of a branch, which gives the answer.
- **Threshold:** the number a question compares against, such as 16 kg.
- **Gini impurity:** the chance that two examples picked at random from a group have different labels.
- **Pure:** a group where every example has the same label.
- **Depth:** how many questions in a row the tree may ask.
- **Recursion:** a function that uses itself on a smaller piece of the problem.

## Next

Lesson 10 builds many trees and lets them vote. The [advanced version](../../advanced/08-decision-trees/) shows a fast way to try every threshold, and a puzzle (XOR) that greedy question-picking cannot see.
