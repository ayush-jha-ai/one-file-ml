# 11 · Gradient boosting

Build a good guess from many tiny, simple guesses added one after another, where each new one fixes what the ones before it still got wrong.

![On the left, six students' test scores against hours of practice, and a step-shaped guess that starts flat and gains steps until it runs through every point. On the right, how wrong the guess still is for each student, and the small one-question tree fitted to those leftovers, which shrink towards 0.](demo.gif)

## Run it

```bash
python gradient_boosting.py
```

It prints:

```
first guess for everyone (the average score): 56.3333
cost after 50 trees: 0.0007
    1.0 hours: predicted  20.03, real 20.0
    2.0 hours: predicted  35.01, real 35.0
    3.0 hours: predicted  59.94, real 60.0
    4.0 hours: predicted  70.06, real 70.0
    5.0 hours: predicted  74.99, real 75.0
    6.0 hours: predicted  77.98, real 78.0
```

## The maths, one piece at a time

### 1. Our data

Six students: hours of practice ($x$) and test score ($y$). The scores rise quickly at first, then level off.

### 2. The first guess: the average

Before any trees, guess the same for everyone: the average score, 56.33. We call it $f_0$.

$$f_0 = \frac{1}{m} \sum_{i=1}^{m} y^{(i)}$$

In the code: [line 102](gradient_boosting.py#L102), `f_0 = average(y)`.

### 3. The leftovers

For each student, how far is the current guess from the real score? These leftovers are called *residuals*:

$$r^{(i)} = y^{(i)} - f(x^{(i)})$$

A positive leftover means "guess higher". A negative one means "guess lower".

In the code: [line 111](gradient_boosting.py#L111), `r[i] = y[i] - f[i]`.

### 4. A tiny tree for the leftovers

A *stump* is a decision tree with only one question: "is $x \le$ threshold?" Each side answers with the average leftover of the students on that side. We try every threshold halfway between two students ([line 44](gradient_boosting.py#L44), `threshold = (values[i] + values[i + 1]) / 2`) and keep the one with the smallest squared error (as in lesson 01) on the leftovers.

In the code: [line 54](gradient_boosting.py#L54) works out one side's answer, `left_value = average(np.array(left))`, and [line 61](gradient_boosting.py#L61) adds up how wrong that answer is, `cost += (r[j] - left_value) ** 2`. [Line 114](gradient_boosting.py#L114) fits the stump, `stump = fit_stump(x, r)`.

### 5. Add a small part of the fix

We do not add the whole stump. We add a fraction of it, set by the *learning rate* $\alpha$, just like the step size in gradient descent:

$$f(x) \leftarrow f(x) + \alpha \cdot \text{stump}(x)$$

Small steps mean each stump only fixes a little, so no single stump can push the guess too far.

In the code: [line 116](gradient_boosting.py#L116), `f[i] = f[i] + alpha * stump_predict(stump, x[i])`, with $\alpha = 0.3$ ([line 13](gradient_boosting.py#L13), `alpha = 3.0e-1`).

### 6. Repeat

Work out the new leftovers, fit another stump, add a fraction of it: 50 times ([line 12](gradient_boosting.py#L12), `number_of_trees = 50`). Each stump looks at what is *still* wrong, so the leftovers shrink every round.

The final guess is the starting average plus a small part of every stump:

$$f(x) = f_0 + \alpha \cdot \text{stump}_1(x) + \alpha \cdot \text{stump}_2(x) + \dots + \alpha \cdot \text{stump}_{50}(x)$$

In the code: [line 130](gradient_boosting.py#L130), `f_x += alpha * stump_predict(stump, x_i)`.

### 7. Why is it called "gradient" boosting?

For the squared-error cost of lesson 01, the leftovers $y - f$ point exactly downhill. Each stump is a step downhill, like gradient descent, except that the steps are taken by adding trees instead of changing weights.

## Try it yourself

| Change | What you will see | Why |
|---|---|---|
| `number_of_trees = 5` | Cost 18.3270 | Five small steps are not enough to reach the scores. |
| `alpha = 1.0` | Cost 0.0005 after 50 trees | Each stump fixes everything it can at once. This fits faster, but on noisier data it copies the noise sooner (lesson 05). |
| `alpha = 0.05` | Cost 6.9041 | Tiny steps need many more trees. Try `number_of_trees = 500` as well. |
| Predict for 10 hours: add `print(predict(f_0, stumps, alpha, 10.0))` | 77.98 | Every stump's question is about the range we trained on, so beyond 6 hours the guess stays flat. Trees cannot continue a trend. |

## Words to know

- **Residual (leftover):** how far the current guess is from the real answer.
- **Stump:** a decision tree with just one question.
- **Boosting:** building a model one small piece at a time, each piece fixing what is still wrong.
- **Learning rate ($\alpha$):** how much of each new piece we keep.
- **Weak learner:** a simple model, like a stump, that is only a little better than guessing on its own.

## Next

Lesson 12 stacks simple units into layers: a neural network. The [advanced version](../../advanced/10-gradient-boosting/) covers yes-or-no questions, deeper trees and when to stop adding trees.
