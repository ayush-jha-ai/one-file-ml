# 01 · Linear regression and gradient descent (advanced)

Fit the straight line (or flat plane) that best predicts a number from other numbers, and learn gradient descent: the optimisation method used to train almost every model in this repository.

New to this? Start with the beginner lessons [01](../../beginner/01-linear-regression/) and [02](../../beginner/02-multiple-features/). This version uses the same formulas, then adds the exact answer in one step, the exact largest learning rate, and where the method breaks.

![Gradient descent fitting a line. Left: the line moving onto the data. Right: the path of (w, b) zig-zagging down a narrow valley in the cost surface to the minimum.](demo.gif)

## Run it

```bash
python model.py
```

```
largest stable alpha: 0.1175, used: 0.1057
w, b found by gradient descent: [133.5636  39.7954 -23.2467],  82.1264
w, b from the normal equation:  [133.5636  39.7954 -23.2467],  82.1264
```

Gradient descent, run at 90% of the largest safe step size, lands on exactly the answer the normal equation gives in one step.

## Intuition

You have points and want a line through them. Any line is described by a slope `w` and an intercept `b`. For a given line, measure how wrong it is: for each point, take the vertical gap between the point and the line, square it, and average. That average is the *cost*. Every pair `(w, b)` has a cost, so the costs form a surface shaped like a bowl. Gradient descent starts anywhere on the bowl, works out which direction is downhill (the *gradient* tells you), takes a small step that way, and repeats. Because the bowl has exactly one lowest point, small enough steps always reach it.

## The maths

**Setup.** We have $m$ examples, each with $n$ features. Example $i$ has a feature vector $\mathbf{x}^{(i)} \in \mathbb{R}^n$ and a target $y^{(i)}$. Stack the feature vectors as the rows of a matrix $X \in \mathbb{R}^{m \times n}$.

**Model.** The prediction for example $i$ is a weighted sum of its features plus an intercept:

$$f_{\mathbf{w},b}(\mathbf{x}^{(i)}) = \mathbf{w} \cdot \mathbf{x}^{(i)} + b = w_1 x_1^{(i)} + w_2 x_2^{(i)} + \dots + w_n x_n^{(i)} + b.$$

For all examples at once, $X\mathbf{w} + b$, where $b$ is added to every entry. In NumPy this is `x @ w + b` ([line 43](model.py#L43), `f_wb = x @ w + b`): the `@` does the beginner lessons' two loops (over examples and over features) in one operation.

**Cost.** Define the error $e^{(i)} = f_{\mathbf{w},b}(\mathbf{x}^{(i)}) - y^{(i)}$. The cost is half the mean squared error:

$$J(\mathbf{w}, b) = \frac{1}{2m}\sum_{i=1}^{m} \left(e^{(i)}\right)^2.$$

**Gradient for one weight.** Differentiate with respect to $w_j$. The sum and the constant $\tfrac{1}{2m}$ pass straight through, so we only need the derivative of one squared term. By the chain rule, with outer function $u^2$ and inner function $u = e^{(i)}$:

$$\frac{\partial}{\partial w_j} \left(e^{(i)}\right)^2 = 2 e^{(i)} \cdot \frac{\partial e^{(i)}}{\partial w_j}.$$

In $e^{(i)} = w_1 x_1^{(i)} + \dots + w_n x_n^{(i)} + b - y^{(i)}$, the only term containing $w_j$ is $w_j x_j^{(i)}$, so $\partial e^{(i)} / \partial w_j = x_j^{(i)}$. The 2 cancels the $\tfrac12$:

$$\frac{\partial J}{\partial w_j} = \frac{1}{m}\sum_{i=1}^{m} e^{(i)} x_j^{(i)}.$$

**All weights at once.** The sum $\sum_i e^{(i)} x_j^{(i)}$ is column $j$ of $X$ dotted with the error vector $\mathbf{e}$. Doing this for every $j$ is the matrix product $X^\top \mathbf{e}$, where $X^\top$ is $X$ turned on its side:

$$\nabla_{\mathbf{w}} J = \frac{1}{m} X^\top \mathbf{e}, \qquad \frac{\partial J}{\partial b} = \frac{1}{m}\sum_{i=1}^{m} e^{(i)}.$$

**Gradient descent.** The gradient points uphill, so step the other way. With learning rate $\alpha > 0$, repeat:

$$\mathbf{w} \leftarrow \mathbf{w} - \alpha \, \nabla_{\mathbf{w}} J, \qquad b \leftarrow b - \alpha \, \frac{\partial J}{\partial b}.$$

**The answer in one step.** Fold the intercept into the weights: append a column of ones to $X$ to get $A = [X \mid \mathbf{1}]$, and let $\boldsymbol{\theta} = (\mathbf{w}, b)$. Then the predictions are $A\boldsymbol{\theta}$, $J = \tfrac{1}{2m}\lVert A\boldsymbol{\theta} - \mathbf{y}\rVert^2$ and, by the result above, $\nabla J = \tfrac{1}{m}A^\top(A\boldsymbol{\theta} - \mathbf{y})$. At the minimum the gradient is zero:

$$\frac{1}{m}A^\top(A\boldsymbol{\theta}^\star - \mathbf{y}) = \mathbf{0} \quad\Longrightarrow\quad A^\top A\,\boldsymbol{\theta}^\star = A^\top \mathbf{y}.$$

These are the *normal equations*. If $A^\top A$ is invertible (no feature is an exact combination of the others) there is exactly one solution.

**How large can the learning rate be?** The cost is quadratic in $\boldsymbol{\theta}$, so its matrix of second derivatives (the *Hessian*) is the constant $H = \tfrac{1}{m}A^\top A$. Using the normal equations, $\tfrac{1}{m}A^\top\mathbf{y} = H\boldsymbol{\theta}^\star$, so the gradient can be rewritten as

$$\nabla J(\boldsymbol{\theta}) = H\boldsymbol{\theta} - H\boldsymbol{\theta}^\star = H(\boldsymbol{\theta} - \boldsymbol{\theta}^\star).$$

Substitute into the update and subtract $\boldsymbol{\theta}^\star$ from both sides. The distance from the answer, $\boldsymbol{\delta}_k = \boldsymbol{\theta}_k - \boldsymbol{\theta}^\star$, evolves as

$$\boldsymbol{\delta}_{k+1} = (I - \alpha H)\,\boldsymbol{\delta}_k.$$

$H$ is symmetric, so it has perpendicular *eigenvectors* (special directions) with real *eigenvalues* $\lambda \ge 0$. Along an eigenvector, multiplying by $I - \alpha H$ multiplies by the number $1 - \alpha\lambda$. After $k$ steps that part of the error has been multiplied by $(1 - \alpha\lambda)^k$, which shrinks to zero if and only if $|1 - \alpha\lambda| < 1$, that is $0 < \alpha < 2/\lambda$. This must hold for every eigenvalue, so

$$\text{gradient descent converges} \iff 0 < \alpha < \frac{2}{\lambda_{\max}(H)}.$$

The slowest direction is the one with the smallest eigenvalue, whose error shrinks by $|1 - \alpha\lambda_{\min}|$ per step. With $\alpha$ near its limit this is about $1 - 2\lambda_{\min}/\lambda_{\max}$. The ratio $\kappa = \lambda_{\max}/\lambda_{\min}$ is the *condition number*. When $\kappa$ is large the bowl is a long, narrow valley: steps bounce across the narrow direction while creeping along the long one. That is the zig-zag in the animation, and the reason beginner lesson 03 scales features.

## Code walkthrough

| Equation | Code | Lines |
|---|---|---|
| $f = X\mathbf{w} + b$ for every example | `f_wb = x @ w + b` | [43](model.py#L43) |
| $J = \frac{1}{2m}\sum_i (e^{(i)})^2$ | `cost = np.sum((f_wb - y) ** 2)`, then `return 1/(2*m) * cost` | [46-48](model.py#L46-L48) |
| $\mathbf{e} = X\mathbf{w} + b - \mathbf{y}$ | `error = x @ w + b - y` | [56](model.py#L56) |
| $\nabla_{\mathbf{w}} J = \frac{1}{m}X^\top\mathbf{e}$ | `dj_dw = x.T @ error`, then `dj_dw *= 1/m` | [61-64](model.py#L61-L64) |
| $\partial J/\partial b = \frac{1}{m}\sum_i e^{(i)}$ | `dj_db = np.sum(error)` | [62](model.py#L62) |
| start at $\mathbf{w} = \mathbf{0}$ | `w_init = np.zeros(x_train.shape[1])` | [16](model.py#L16) |
| $\mathbf{w} \leftarrow \mathbf{w} - \alpha\nabla_{\mathbf{w}}J$, $b \leftarrow b - \alpha\,\partial J/\partial b$ | `b = b - alpha * dj_db` and `w = w - alpha * dj_dw` | [81-82](model.py#L81-L82) |
| $A = [X \mid \mathbf{1}]$ | `np.column_stack([x, np.ones(x.shape[0])])` | [95](model.py#L95) |
| $A^\top A\,\boldsymbol{\theta}^\star = A^\top\mathbf{y}$ | `theta = np.linalg.solve(A.T @ A, A.T @ y)` | [105](model.py#L105) |
| $H = \frac{1}{m}A^\top A$ | `H = 1/m * A.T @ A` | [115](model.py#L115) |
| $\alpha_{\max} = 2/\lambda_{\max}(H)$ | `return 2 / np.linalg.eigvalsh(H).max()` | [121](model.py#L121) |

`np.linalg.solve` finds $\boldsymbol\theta$ directly instead of computing the inverse of $A^\top A$, which is faster and more accurate. `eigvalsh` is used instead of `eigvals` because $H$ is symmetric: it is faster and guarantees real eigenvalues.

The tests in [`test_model.py`](test_model.py) check:
- the normal equation and gradient descent against scikit-learn (to `1e-10` and `1e-8`);
- the cost and gradients against PyTorch autograd (to `1e-10`);
- the learning-rate limit on both sides.

Every example below is also run by the test suite, so its numbers stay correct.

## Where it breaks

Run these from inside this folder.

**1. A learning rate 1% too large diverges.** The limit $2/\lambda_{\max}$ is a cliff, not a guideline.

```python
import numpy as np
from model import gradient_descent, max_stable_learning_rate

rng = np.random.default_rng(0)
x_train = rng.normal(size=(100, 3))
y_train = x_train @ np.array([1.0, -2.0, 0.5]) + rng.normal(scale=0.1, size=100)

limit = max_stable_learning_rate(x_train)                         # about 1.61
_, _, ok, _ = gradient_descent(x_train, y_train, np.zeros(3), 0, 0.99 * limit, 2000)
_, _, bad, _ = gradient_descent(x_train, y_train, np.zeros(3), 0, 1.01 * limit, 2000)
print(ok[-1], bad[-1])                                            # 0.0040  7.9e+33
assert ok[-1] < 0.005 and bad[-1] > 1e30
```

**2. Unscaled features: the cost looks finished, the weights are wrong.** House size in square metres (around 100) next to number of rooms (around 3) gives a condition number around 400,000. After 10,000 steps the cost is within 6% of the best possible, which looks converged, but the rooms weight is 11% off and the intercept has the wrong sign. Standardising each feature (beginner lesson 03) brings the condition number close to 1, and gradient descent matches the exact answer to 10 decimal places in 100 steps.

```python
import numpy as np
from model import cost_function, gradient_descent, max_stable_learning_rate, normal_equation

rng = np.random.default_rng(0)
size, rooms = rng.normal(100, 20, 200), rng.normal(3, 1, 200)
y_train = 0.5 * size + 10 * rooms + rng.normal(0, 5, 200)
x_train = np.column_stack([size, rooms])

w_best, b_best = normal_equation(x_train, y_train)
alpha = 0.9 * max_stable_learning_rate(x_train)
w, b, cost_history, _ = gradient_descent(x_train, y_train, np.zeros(2), 0, alpha, 10_000)
ratio = cost_history[-1] / cost_function(x_train, y_train, w_best, b_best)
print(ratio)                          # 1.05: the cost looks nearly done
print(w, w_best)                      # [0.518 9.19] vs [0.517 10.30]
print(b, b_best)                      # 0.62 vs -2.52
assert ratio < 1.06 and abs(w[1] - w_best[1]) > 1.0 and b * b_best < 0

x_scaled = (x_train - x_train.mean(axis=0)) / x_train.std(axis=0)
alpha = 0.9 * max_stable_learning_rate(x_scaled)
w_s, b_s, _, _ = gradient_descent(x_scaled, y_train, np.zeros(2), 0, alpha, 100)
w_exact, b_exact = normal_equation(x_scaled, y_train)
assert np.allclose(w_s, w_exact, atol=1e-9) and abs(b_s - b_exact) < 1e-9
```

**3. One bad point drags the whole line.** Squaring the errors means a point 39 units away costs 1,521, so the fit gives up accuracy everywhere else to reduce that single cost.

```python
import numpy as np
from model import normal_equation

x_train = np.arange(20.0)
y_train = 2 * x_train + 1        # a perfect line: slope 2, intercept 1
y_train[-1] = 0                  # one corrupted reading (should be 39)
w, b = normal_equation(x_train[:, None], y_train)
print(w, b)                      # [1.443] 4.343
assert abs(w[0] - 2) > 0.5
```

**4. Duplicated features: the normal equation fails, gradient descent quietly picks one answer.** If one feature is an exact copy of another, $A^\top A$ cannot be inverted and there are infinitely many equally good weight vectors. `np.linalg.solve` raises an error. Gradient descent started from zero never fails: it converges to the solution with the smallest $\lVert\boldsymbol\theta\rVert$, which splits the weight equally between the copies. That split is not a property of the data, so neither weight on its own means anything.

```python
import numpy as np
from model import gradient_descent, normal_equation

rng = np.random.default_rng(0)
x1 = rng.normal(size=100)
x_train = np.column_stack([x1, x1])                  # second feature is a copy
y_train = 3 * x1 + rng.normal(scale=0.1, size=100)

try:
    normal_equation(x_train, y_train)
    raise AssertionError("expected a singular matrix")
except np.linalg.LinAlgError as err:
    print(err)                                       # Singular matrix

w, b, _, _ = gradient_descent(x_train, y_train, np.zeros(2), 0, 0.2, 2000)
print(w)                                             # [1.503 1.503]: the true 3 split in two
assert np.isclose(w[0], w[1]) and np.isclose(w.sum(), 3, atol=0.01)
```

Why the smallest norm: each update adds a multiple of $A^\top\mathbf{e}$, a combination of the rows of $A$. Starting from zero, $\boldsymbol\theta$ can never pick up any part the rows cannot produce, and the one solution with no such part is the shortest one. Start somewhere else and you get a different answer with the same cost.

## Common mistakes

- **"Gradient descent and the normal equation can give different answers."** When $A^\top A$ is invertible they solve the same problem, which has exactly one minimum. Any difference is unfinished optimisation, not a different model. `python model.py` shows them agreeing to 4 decimal places, and the tests to `1e-8`.
- **"A bigger learning rate is always faster."** Speed improves as $\alpha$ grows only until the steepest direction starts to overshoot. Beyond $2/\lambda_{\max}$ the error grows on every step. If the cost goes up, lower the learning rate before changing anything else.
- **"Linear regression can only fit straight lines."** *Linear* means linear in the parameters $\mathbf{w}$, not in the inputs. Use columns $x, x^2, x^3$ as features and the same code fits a cubic (beginner lesson 05).
- **"A bigger weight means a more important feature."** A weight's size depends on the feature's units. Measure size in square centimetres instead of square metres and its weight shrinks by a factor of 10,000, with no change in predictions. Compare weights only after standardising, and even then see example 4.
- **"The $\frac12$ (or the $\frac1m$) is essential."** Either can be dropped. That rescales the gradient by a constant, which is the same as changing the learning rate. What matters is that the code and the learning rate use the same convention, because the safe range of $\alpha$ moves with it.

## Further reading

- Hastie, Tibshirani and Friedman, *The Elements of Statistical Learning*, 2nd edition (2009), chapter 3: least squares, its geometry, and what to do when features are correlated.
- Strang, *Introduction to Linear Algebra*, chapter on orthogonality and least squares: the normal equations as a projection.
- Boyd and Vandenberghe, *Convex Optimization* (2004), chapter 9: gradient descent and how the condition number controls its speed.
- Goodfellow, Bengio and Courville, *Deep Learning* (2016), chapter 4: gradient-based optimisation and the role of the Hessian.
- Cauchy, "Méthode générale pour la résolution des systèmes d'équations simultanées", *Comptes Rendus de l'Académie des Sciences* 25 (1847): the original description of gradient descent.
