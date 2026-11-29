# 03 · Regularisation: L1 versus L2 (advanced)

Add a penalty on the size of the weights so the model cannot chase noise. L2 (ridge) shrinks every weight a little; L1 (lasso) sets some weights to exactly zero, which also chooses which features to keep.

New to this? Start with beginner lesson [05](../../beginner/05-overfitting/), which uses the L2 penalty with gradient descent. This version adds the exact ridge answer, the L1 penalty and the coordinate-descent method that solves it.

![Left: cost contours meeting a shrinking circle (L2) and a shrinking diamond (L1). The L1 solution lands on a corner, where one weight is exactly zero. Right: ten weights on the diabetes dataset; as the budget shrinks, lasso switches weights off one by one while ridge only shrinks them.](demo.gif)

## Run it

```bash
python model.py
```

```
ridge (lambda_ = 0.5): w = [53.3529 67.2539 -3.9772], b = 149.4256
lasso (lambda_ = 6.0): w = [115.5705  62.4631   0.    ], b =  21.7718
lambda_ at which lasso sets every weight to 0: 124.4444
```

The third feature (distance to the sea) has nothing to do with the price. Lasso sets its weight to exactly 0; ridge only makes it small.

## Intuition

A model with many weights can fit the training data's noise as well as its signal. Regularisation adds a cost for large weights, so the model only keeps a large weight if it reduces the error enough to pay for it. L2 charges the *square* of each weight. That cost becomes negligible near zero, so weights get small but never reach zero. L1 charges the *absolute value*, which costs the same per unit however small the weight already is. So it is often cheapest to switch a weight off completely. Geometrically, the L1 penalty's contour is a diamond with corners on the axes, and the best fit usually touches it at a corner.

## The maths

**Two penalised problems.** We have $m$ examples and $n$ features. Both problems use the same data term, so the only difference is the penalty. With $\lambda \ge 0$:

$$\text{ridge: } \min_{\mathbf{w}, b}\ \frac{1}{2m}\lVert\mathbf{y} - X\mathbf{w} - b\rVert^2 + \frac{\lambda}{2}\lVert\mathbf{w}\rVert_2^2, \qquad \text{lasso: } \min_{\mathbf{w}, b}\ \frac{1}{2m}\lVert\mathbf{y} - X\mathbf{w} - b\rVert^2 + \lambda\lVert\mathbf{w}\rVert_1,$$

where $\lVert\mathbf{w}\rVert_2^2 = \sum_j w_j^2$ and $\lVert\mathbf{w}\rVert_1 = \sum_j |w_j|$. The $\tfrac12$ factors only make the derivatives tidy. Beginner lesson 05 wrote the ridge penalty as $\tfrac{\lambda}{2m}\lVert\mathbf{w}\rVert^2$; that is the same thing with its $\lambda$ equal to $m$ times this one.

**Removing the intercept.** $b$ is not penalised. Setting the derivative of either cost with respect to $b$ to zero gives $\sum_i (y^{(i)} - \mathbf{w}\cdot\mathbf{x}^{(i)} - b) = 0$, so

$$b = \bar{y} - \mathbf{w}\cdot\bar{\mathbf{x}}.$$

Substituting back replaces every $x_j^{(i)}$ by $x_j^{(i)} - \bar{x}_j$ and every $y^{(i)}$ by $y^{(i)} - \bar{y}$. So we centre the data, solve for $\mathbf{w}$ with no intercept, and recover $b$ at the end. From here on, $X$ and $\mathbf{y}$ mean the centred versions.

**Ridge has an exact answer.** The gradient is $-\tfrac1m X^\top(\mathbf{y} - X\mathbf{w}) + \lambda\mathbf{w}$. Setting it to zero:

$$\left(\tfrac{1}{m}X^\top X + \lambda I\right)\mathbf{w} = \tfrac{1}{m}X^\top\mathbf{y}.$$

$\tfrac1m X^\top X$ has eigenvalues $s_k \ge 0$, so the matrix on the left has eigenvalues $s_k + \lambda > 0$. It can always be solved when $\lambda > 0$, even with duplicated features (advanced 01, example 4). In the eigenvector directions, ridge multiplies each part of the unpenalised answer by

$$\frac{s_k}{s_k + \lambda},$$

which is less than 1 but never 0. Ridge shrinks every direction and switches none off. The directions with small $s_k$ (the ones the data barely pins down) are shrunk most.

**Lasso has no exact formula, because $|w|$ has a corner at 0.** But the problem in one weight at a time, with the others held still, can be solved exactly. Let $\mathbf{r}_{-j} = \mathbf{y} - \sum_{k \ne j}\mathbf{x}_k w_k$ be what is left over ignoring feature $j$. Expanding the square, the cost as a function of $w_j$ alone is

$$f(w_j) = \frac{z_j}{2}w_j^2 - \rho_j w_j + \lambda|w_j| + \text{const}, \qquad z_j = \frac{\mathbf{x}_j\cdot\mathbf{x}_j}{m}, \quad \rho_j = \frac{\mathbf{x}_j\cdot\mathbf{r}_{-j}}{m}.$$

Minimise it case by case:

- If $w_j > 0$, then $|w_j| = w_j$ and $f'(w_j) = z_jw_j - \rho_j + \lambda = 0$ gives $w_j = (\rho_j - \lambda)/z_j$. This is positive only when $\rho_j > \lambda$.
- If $w_j < 0$, then $|w_j| = -w_j$ and the same step gives $w_j = (\rho_j + \lambda)/z_j$. This is negative only when $\rho_j < -\lambda$.
- If $|\rho_j| \le \lambda$, neither case fits, so the minimum is at the corner, $w_j = 0$.

All three cases are one formula, the *soft-thresholding* operator $S$:

$$w_j = \frac{S(\rho_j, \lambda)}{z_j}, \qquad S(\rho, \lambda) = \operatorname{sign}(\rho)\max(|\rho| - \lambda,\ 0).$$

*Coordinate descent* cycles through $j = 1, \dots, n$ applying this update until nothing changes. Each update can only lower the cost, and the cost is convex, so this reaches the global minimum. In code, $\mathbf{r}_{-j}$ is never formed: with the full leftover $\mathbf{r}$, $\mathbf{r}_{-j} = \mathbf{r} + \mathbf{x}_jw_j$, so $\rho_j = \mathbf{x}_j\cdot\mathbf{r}/m + z_jw_j$.

**Why L1 gives exact zeros and L2 does not.** Near $w = 0$, the L2 penalty's slope is $\lambda w$, which vanishes, so any small benefit from the data outweighs it. The L1 penalty's slope is $\pm\lambda$ however close $w$ is to 0, so a feature has to earn at least $\lambda$ of match with the leftovers ($|\rho_j| > \lambda$) before it is allowed to be non-zero.

**When does lasso select nothing?** With $\mathbf{w} = \mathbf{0}$ the leftover is $\mathbf{y}$, so $\rho_j = \mathbf{x}_j\cdot\mathbf{y}/m$. Every weight stays at zero exactly when every $|\rho_j| \le \lambda$:

$$\lambda_{\max} = \max_j \frac{|\mathbf{x}_j\cdot\mathbf{y}|}{m}.$$

**Penalty and ball are two views of one problem.** For each $\lambda$ there is a radius $t$ such that the penalised problem has the same answer as minimising the data term subject to $\lVert\mathbf{w}\rVert \le t$. The left panel of the animation draws that ball: a circle for L2, a diamond for L1. The answer is where the smallest cost contour touches the ball, and the diamond's corners stick out towards the contours.

## Code walkthrough

| Equation | Code | Lines |
|---|---|---|
| centre: $\bar{\mathbf{x}}$, $\bar{y}$ | `x_mean = np.mean(x, axis=0)` | [35](model.py#L35) |
| the two costs | `return cost + lambda_ * np.sum(np.abs(w))` and `return cost + lambda_/2 * np.sum(w ** 2)` | [47-48](model.py#L47-L48) |
| $(\tfrac1m X^\top X + \lambda I)\mathbf{w} = \tfrac1m X^\top\mathbf{y}$ | `w = np.linalg.solve(1/m * xc.T @ xc + lambda_ * np.eye(n), 1/m * xc.T @ yc)` | [57](model.py#L57) |
| $b = \bar{y} - \mathbf{w}\cdot\bar{\mathbf{x}}$ | `b = y_mean - x_mean @ w` | [58](model.py#L58), [102](model.py#L102) |
| $S(\rho, \lambda) = \operatorname{sign}(\rho)\max(\lvert\rho\rvert - \lambda, 0)$ | `np.sign(rho) * np.maximum(np.abs(rho) - lambda_, 0.0)` | [66](model.py#L66) |
| $z_j = \mathbf{x}_j\cdot\mathbf{x}_j/m$ | `z = 1/m * np.sum(xc ** 2, axis=0)` | [78](model.py#L78) |
| $\rho_j = \mathbf{x}_j\cdot\mathbf{r}/m + z_jw_j$ | `rho = (xc[:, j] @ r) / m + z[j] * w[j]` | [90](model.py#L90) |
| $w_j = S(\rho_j, \lambda)/z_j$ | `w_new = soft_threshold(rho, lambda_) / z[j]` | [91](model.py#L91) |
| keep $\mathbf{r} = \mathbf{y} - X\mathbf{w}$ up to date | `r -= xc[:, j] * (w_new - w[j])` | [94](model.py#L94) |
| stop when a full sweep changes nothing | `if largest_change < tol:` | [99](model.py#L99) |
| $\lambda_{\max} = \max_j\lvert\mathbf{x}_j\cdot\mathbf{y}\rvert/m$ | `return np.max(np.abs(xc.T @ yc)) / m` | [111](model.py#L111) |

Updating the leftovers in place (line 94) makes each single-weight update cost $O(m)$ instead of the $O(mn)$ needed to recompute $X\mathbf{w}$.

The tests check:
- ridge against scikit-learn's `Ridge(alpha = m·λ)` (to `1e-10`);
- lasso against `Lasso(alpha = λ)` (to `1e-8`), including that both select exactly the same features;
- the lasso answer against the optimality conditions derived above (to `1e-9`), with no library involved;
- that $\lambda_{\max}$ is exact.

(scikit-learn calls the penalty strength `alpha`; here `alpha` always means the learning rate, so the penalty is `lambda_`.)

## Where it breaks

**1. Correlated features: lasso's choice is arbitrary.** Two features that both measure the same thing are interchangeable, so lasso tends to keep one and drop the other, and which one it keeps can flip when a few rows change. Ridge splits the weight between them and stays put. On four bootstrap resamples of the same 100 rows:

```python
import numpy as np
from model import lasso, ridge

rng = np.random.default_rng(0)
x = rng.normal(size=100)
X = np.column_stack([x + rng.normal(0, 0.05, 100), x + rng.normal(0, 0.05, 100)])
y = 2 * x + rng.normal(0, 0.5, 100)

lasso_w1, ridge_w1 = [], []
for seed in range(4):
    rows = np.random.default_rng(seed).integers(0, 100, 100)   # resample rows
    lasso_w1.append(lasso(X[rows], y[rows], 0.1)[0][0])
    ridge_w1.append(ridge(X[rows], y[rows], 0.1)[0][0])
print(np.round(lasso_w1, 2))     # [0.13 1.85 0.65 1.18]: anywhere from "ignore" to "everything"
print(np.round(ridge_w1, 2))     # [0.91 0.96 0.92 0.95]
assert np.ptp(lasso_w1) > 1.5 and np.ptp(ridge_w1) < 0.1
```

**2. The penalty depends on units.** The same $\lambda$ costs a feature measured in kilometres 1,000 times more, per unit of effect, than the same feature in metres, because its weight must be 1,000 times larger. Change one feature's units and lasso drops it. Standardise features before penalising.

```python
import numpy as np
from model import lasso

rng = np.random.default_rng(0)
X = rng.normal(size=(200, 3))
y = X @ np.array([1.0, 1.0, 1.0]) + rng.normal(0, 1, 200)
print(lasso(X, y, 0.3)[0])                  # [0.58 0.59 0.70]: all three kept

X_km = X.copy()
X_km[:, 0] /= 1000                          # feature 0 now in km instead of m
print(lasso(X_km, y, 0.3)[0])               # [0.   0.58 0.64]: feature 0 dropped
assert np.all(lasso(X, y, 0.3)[0] != 0) and lasso(X_km, y, 0.3)[0][0] == 0
```

**3. Lasso also shrinks the features it keeps.** The soft threshold subtracts $\lambda$ from every surviving $\rho_j$, so the true weights 5, 3, 2 come out as 4.40, 2.54, 1.47. If you want lasso only for *selection*, refit ordinary least squares on the selected features.

```python
import numpy as np
from model import lasso

rng = np.random.default_rng(0)
X = rng.normal(size=(500, 10))
y = X @ np.r_[5.0, 3.0, 2.0, np.zeros(7)] + rng.normal(0, 1, 500)

w, _ = lasso(X, y, 0.5)
print(np.round(w[:3], 2))                                  # [4.4  2.54 1.47]
keep = w != 0
A = np.column_stack([X[:, keep], np.ones(500)])
refit = np.linalg.lstsq(A, y, rcond=None)[0]
print(np.round(refit[:3], 2))                              # [4.94 2.98 1.96]
assert np.all(np.abs(w[:3] - [5, 3, 2]) > 0.4) and np.all(np.abs(refit[:3] - [5, 3, 2]) < 0.1)
```

**4. More features than examples: lasso keeps at most $m$.** With 20 examples and 100 features, of which 30 truly matter, lasso never selects more than 20, however small $\lambda$ is. Here only 3 of its picks are real.

```python
import numpy as np
from model import lasso

rng = np.random.default_rng(0)
X = rng.normal(size=(20, 100))                              # n = 20 rows, 100 features
y = X @ np.r_[np.ones(30), np.zeros(70)]                    # 30 features matter, no noise
for lambda_ in (0.1, 0.01):
    w, _ = lasso(X, y, lambda_, tol=1e-10)
    print(lambda_, np.count_nonzero(w), np.count_nonzero(w[:30]))   # 18 3, then 19 3
    assert np.count_nonzero(w) <= 20 and np.count_nonzero(w[:30]) == 3
```

Coordinate descent slows down as $\lambda \to 0$. At $\lambda = 0.001$, stopping after 10,000 sweeps leaves 21 non-zero weights. That is more than the solution can have, so the count itself tells you the solver had not converged. With 100,000 sweeps it settles at 19.

The elastic net (both penalties at once) was designed to fix examples 1 and 4: its L2 part makes correlated features share weight and lifts the limit of $n$ selected features.

## Common mistakes

- **"The same $\lambda$ means the same strength for L1 and L2."** They are on different scales: one charges $\tfrac\lambda2 w^2$, the other $\lambda|w|$. To compare them, match something meaningful, such as the size of the constraint ball (as in the animation) or validation error. Never match the raw $\lambda$. (That is why `python model.py` uses a different $\lambda$ for each.)
- **"Lasso set a weight to zero, so that feature is irrelevant."** It may be a near-copy of a feature that was kept (example 1). A zero means "not needed *given the others*", and it can change with a different sample.
- **"Penalise the intercept too; it is just another weight."** Then adding 100 to every $y$ no longer adds 100 to every prediction, and the result depends on where you put zero on the $y$ scale. Centre the data, or leave $b$ out of the penalty.
- **"Regularisation is only about overfitting."** It also turns problems with no unique answer into problems with exactly one. Ridge solves the duplicated-feature case from advanced 01, where the closed form failed.
- **"Lasso is the Bayesian answer with a Laplace prior, so the zeros are what the posterior says."** Lasso is the posterior *mode* under that prior. The posterior *mean* is never exactly zero. Exact zeros come from taking the mode, not from the prior itself.

## Further reading

- Hoerl and Kennard, "Ridge regression: biased estimation for nonorthogonal problems", *Technometrics* 12(1) (1970).
- Tibshirani, "Regression shrinkage and selection via the lasso", *Journal of the Royal Statistical Society, Series B* 58(1) (1996).
- Zou and Hastie, "Regularization and variable selection via the elastic net", *Journal of the Royal Statistical Society, Series B* 67(2) (2005).
- Friedman, Hastie and Tibshirani, "Regularization paths for generalized linear models via coordinate descent", *Journal of Statistical Software* 33(1) (2010): the algorithm used here, as implemented in `glmnet`.
- Hastie, Tibshirani and Friedman, *The Elements of Statistical Learning*, 2nd edition (2009), section 3.4: shrinkage methods and the ridge eigenvalue view.
- Hastie, Tibshirani and Wainwright, *Statistical Learning with Sparsity: The Lasso and Generalizations* (2015).
