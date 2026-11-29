# 10 · Random forests

Ask many slightly different decision trees the same question and go with the most popular answer, like asking a crowd instead of one person.

![The cats and dogs from lesson 09 and a new animal (a star). The background shows the share of trees that say "dog", redder for more. As trees are added one by one, the colours blend, and the count of dog and cat votes for the new animal goes up.](demo.gif)

## Run it

```bash
python random_forest.py
```

It prints:

```
votes from the 7 trees (0 = cat, 1 = dog): [0, 1, 1, 0, 0, 0, 1]
the forest says a 6 kg animal with 12 cm ears is a cat
```

Four trees say cat and three say dog, so the forest says cat. Lesson 09's single tree said dog. Section 5 explains why they disagree.

## The maths, one piece at a time

This lesson uses lesson 09's tree almost unchanged. Two new ideas make each tree a little different.

### 1. Idea one: each tree gets its own copy of the data

A *bootstrap sample* is made by picking $m$ animals at random from our $m$ animals, putting each one back before the next pick. Some animals get picked twice, and some not at all. Each tree learns from its own sample, so each tree sees a slightly different world.

In the code: [line 134](random_forest.py#L134) picks the animals, `rows = rng.integers(0, m, m)`, which means "$m$ random whole numbers from 0 up to $m - 1$". [Line 142](random_forest.py#L142) gives each tree its own sample, `x_sample, y_sample = bootstrap_sample(x, y, rng)`.

How likely is it that one particular animal is left out? Each pick misses it with chance $\frac{m-1}{m}$, so all $m$ picks miss it with chance

$$\left( \frac{m-1}{m} \right)^m = \left( \frac{5}{6} \right)^6 \approx 0.33$$

for our 6 animals. About a third of the trees never see any given animal.

### 2. Idea two: each question looks at only one random feature

In lesson 09, every question tried every feature. Here, each question gets one feature picked at random, and only finds the best threshold for that feature. This stops every tree asking the same first question.

In the code: [line 107](random_forest.py#L107), `feature = rng.integers(x.shape[1])`. The rest is lesson 09's threshold search ([line 81](random_forest.py#L81), `threshold = (values[i] + values[i + 1]) / 2`).

### 3. Randomness you can repeat

`rng` is a random number generator. Starting it from the same *seed* gives the same "random" choices every time, so your forest matches this page ([line 23](random_forest.py#L23), `seed = 0`).

### 4. Let the trees vote

Every tree answers the question, and the most common answer wins.

In the code: [line 153](random_forest.py#L153) collects each tree's answer, `votes.append(predict(tree, x_new))`, and [line 155](random_forest.py#L155) picks the winner, `prediction = majority(np.array(votes))`. We use 7 trees, each allowed 2 questions ([lines 21 and 22](random_forest.py#L21-L22), `number_of_trees = 7` and `max_depth = 2`).

### 5. Why does the forest disagree with lesson 09?

The only evidence that "light animals with long ears are dogs" is one small dog. About a third of the bootstrap samples leave that dog out. Other trees are given only the weight feature for their questions. Either way, those trees learn "light animals are cats". A single tree trusts the one small dog completely. The forest asks: how many different views of the data agree? Here, not quite enough.

Neither answer is certainly right. With one example to go on, nobody can be sure. What the forest gives you is an answer that does not hang on a single animal.

## Try it yourself

| Change | What you will see | Why |
|---|---|---|
| `number_of_trees = 1` | `[0]`, cat | One tree, trained on one random sample. |
| `number_of_trees = 101` | 41 dog votes and 60 cat votes, so cat | With many trees, the share of votes settles down. About 4 in 10 trees say dog. |
| `seed = 4` | `[1, 1, 0, 0, 1, 1, 1]`, dog | A different set of 7 random trees can tip a close vote the other way. That is a sign the answer is uncertain. |
| `x_new = np.array([30.0, 8.0])` | `[0, 1, 1, 1, 0, 1, 1]`, dog | 5 of 7 trees agree. The other two were given random copies with no big dogs in them, only the small 5 kg dog, so they learned "anything over 5.5 kg is a cat". The vote outweighs them. |

## Words to know

- **Ensemble:** a group of models whose answers are combined.
- **Bootstrap sample:** a random copy of the data, made by picking with replacement.
- **With replacement:** putting each pick back, so it can be picked again.
- **Random feature choice:** letting each question look at only some of the features.
- **Seed:** the starting point of a random number generator. The same seed gives the same choices.
- **Majority vote:** the answer given by the most trees wins.

## Next

Lesson 11 also combines many trees, but builds them one after another, each fixing the last one's mistakes. The [advanced version](../../advanced/09-random-forests/) shows why averaging trees helps, and why adding more trees eventually stops helping.
