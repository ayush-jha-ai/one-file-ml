# 02 · Logistic regression (advanced)

Predict the probability of a yes/no outcome, such as spam or not spam, from a weighted sum of features. This is the simplest classifier that outputs a probability, and its cost is the one neural network classifiers use.

New to this? Start with beginner lesson [04](../../beginner/04-logistic-regression/). This version adds several features, a penalty on big weights, where the cost comes from, and Newton's method, which finishes in a handful of steps.

![Left: the probability of class 1 shading from blue to orange, with the 0.5 boundary line rotating into place. Right: gradient descent's cost falling slowly while Newton's method reaches the minimum in six steps.](demo.gif)

## Run it

```bash
python model.py
```

```
gradient descent, 10000 steps: w = [2.1244 0.9822], b =  -5.4039
Newton's method,   8 steps:     w = [2.1276 1.0004], b =  -5.4410
chance each tumour is harmful: [0.03 0.21 0.32 0.58 0.87 0.99]
```

Newton's method reaches the exact answer (the same as scikit-learn's) in 8 steps. Gradient descent, after 10,000 steps, is still slightly short.

## Intuition

Linear regression outputs any number, but a probability must lie between 0 and 1. Logistic regression computes the same weighted sum, called the *logit*, then squashes it with the S-shaped *sigmoid*: large positive sums map near 1, large negative sums near 0, and zero maps to exactly 0.5. The points where the sum is zero form a straight line (a flat plane with more features), which is the decision boundary. Training chooses the weights that make the observed labels as probable as possible. That is the same as minimising *cross-entropy*, a cost that punishes confident wrong answers very heavily.

## The maths

**Model.** For example $i$ with features $\mathbf{x}^{(i)} \in \mathbb{R}^n$ and label $y^{(i)} \in \{0, 1\}$:

$$z^{(i)} = \mathbf{w}\cdot\mathbf{x}^{(i)} + b, \qquad f_{\mathbf{w},b}(\mathbf{x}^{(i)}) = g(z^{(i)}) = \frac{1}{1 + e^{-z^{(i)}}}.$$

$f$ is the predicted probability that $y = 1$. Solving $f = g(z)$ for $z$ gives $z = \log\frac{f}{1-f}$, the log-odds. So the model says: *the log-odds are linear in the features*.

**Derivative of the sigmoid.** Write $g(z) = (1 + e^{-z})^{-1}$ and use the chain rule:

$$g'(z) = \frac{e^{-z}}{(1 + e^{-z})^2} = \underbrace{\frac{1}{1 + e^{-z}}}_{g(z)} \cdot \underbrace{\frac{e^{-z}}{1 + e^{-z}}}_{1 - g(z)} = g(z)\,\big(1 - g(z)\big).$$

**Cost from likelihood.** The model gives label $y$ probability $f$ if $y = 1$ and $1 - f$ if $y = 0$. Both cases fit in one expression: $f^{y}(1-f)^{1-y}$. Treating examples as independent, the likelihood of all the labels is the product of these. Products of many small numbers are awkward, so take the log (which turns products into sums and has the same best point). Then negate it and average, to get something to minimise:

$$J(\mathbf{w}, b) = -\frac{1}{m}\sum_{i=1}^{m}\Big[y^{(i)} \log f^{(i)} + (1 - y^{(i)})\log(1 - f^{(i)})\Big].$$

This is the *binary cross-entropy*, or *log loss*: beginner lesson 04's "surprise" cost.

**The same cost in terms of $z$.** Since $\log g(z) = -\log(1 + e^{-z})$ and $\log(1-g(z)) = -z - \log(1 + e^{-z})$, one example's cost is

$$y\log(1+e^{-z}) + (1-y)\big(z + \log(1+e^{-z})\big) = \log(1+e^{-z}) + z - yz = \log(1+e^{z}) - yz,$$

where the last step uses $\log(1+e^{-z}) + z = \log\big(e^{z}(1+e^{-z})\big) = \log(1+e^{z})$. The code uses this form because it never takes $\log 0$.

**Gradient.** Differentiate $\log(1 + e^z) - yz$ with respect to $z$:

$$\frac{\partial}{\partial z} = \frac{e^z}{1+e^z} - y = g(z) - y = f - y.$$

Since $\partial z^{(i)}/\partial w_j = x_j^{(i)}$ and $\partial z^{(i)}/\partial b = 1$, the chain rule gives

$$\nabla_{\mathbf{w}}J = \frac{1}{m}X^\top(\mathbf{f} - \mathbf{y}), \qquad \frac{\partial J}{\partial b} = \frac{1}{m}\sum_{i}(f^{(i)} - y^{(i)}).$$

This has exactly the form of linear regression's gradient. But $\mathbf{f}$ depends on $\mathbf{w}$ through the sigmoid, so setting the gradient to zero gives an equation with no closed-form solution. We have to iterate.

**Penalty on big weights.** As in beginner lesson 05, add $\tfrac{\lambda}{2m}\lVert\mathbf{w}\rVert^2$ to the cost, which adds $\tfrac{\lambda}{m}\mathbf{w}$ to $\nabla_{\mathbf{w}}J$. The intercept is not penalised. scikit-learn minimises $\tfrac12\lVert\mathbf{w}\rVert^2 + C\sum_i \text{cost}_i$. Multiply our cost by $m/\lambda$ and the two match exactly when $C = 1/\lambda$.

**Hessian, and why the cost is convex.** Let $A = [X \mid \mathbf{1}]$ and $\boldsymbol\theta = (\mathbf{w}, b)$, so $\nabla J = \tfrac1m A^\top(\mathbf{f} - \mathbf{y})$. Differentiate once more. Using $\partial f^{(i)}/\partial\theta_k = f^{(i)}(1-f^{(i)})\,a_{ik}$ (the sigmoid derivative and the chain rule):

$$H = \frac{1}{m}A^\top S A, \qquad S = \operatorname{diag}\big(f^{(1)}(1-f^{(1)}), \dots, f^{(m)}(1-f^{(m)})\big),$$

plus $\tfrac{\lambda}{m}$ on the diagonal entries for $\mathbf{w}$. For any vector $\mathbf{v}$, $\mathbf{v}^\top H\mathbf{v} = \tfrac1m\sum_i f^{(i)}(1-f^{(i)})(\mathbf{a}_i\cdot\mathbf{v})^2 \ge 0$, so the cost curves upward in every direction: it is convex, and any minimum gradient descent finds is the global one.

**Newton's method.** Approximate the cost near the current $\boldsymbol\theta$ by a bowl (its second-order Taylor expansion): $J(\boldsymbol\theta + \boldsymbol\Delta) \approx J + \mathbf{g}\cdot\boldsymbol\Delta + \tfrac12\boldsymbol\Delta^\top H\boldsymbol\Delta$, where $\mathbf{g}$ is the gradient. Setting the derivative with respect to $\boldsymbol\Delta$ to zero gives $\mathbf{g} + H\boldsymbol\Delta = \mathbf{0}$, so jump straight to that bowl's bottom:

$$\boldsymbol\theta \leftarrow \boldsymbol\theta - H^{-1}\mathbf{g}.$$

Near the answer, the error roughly squares at each step: $10^{-2}$, then $10^{-4}$, then $10^{-8}$. That is why Newton finishes in about 6 steps while gradient descent is still visibly short after 400. The price is solving an $(n+1)\times(n+1)$ system of equations each step, which is too expensive when $n$ is in the millions.

## Code walkthrough

| Equation | Code | Lines |
|---|---|---|
| $g(z) = 1/(1+e^{-z})$, in two forms so `exp` never overflows | `g[positive] = 1 / (1 + np.exp(-z[positive]))` and `g[~positive] = e_z / (1 + e_z)` | [39-41](model.py#L39-L41) |
| $f = g(X\mathbf{w} + b)$ | `return sigmoid(x @ w + b)` | [47](model.py#L47) |
| predict 1 if $f \ge$ threshold | `(predict_probability(x, w, b) >= threshold)` | [52](model.py#L52) |
| $\sum_i[\log(1+e^{z^{(i)}}) - y^{(i)}z^{(i)}]$ | `cost = np.sum(np.logaddexp(0, z) - y * z)` | [63](model.py#L63) |
| $+ \frac\lambda2\lVert\mathbf{w}\rVert^2$, then divide by $m$ | `penalty = lambda_/2 * np.sum(w ** 2)`, `return 1/m * (cost + penalty)` | [66-68](model.py#L66-L68) |
| $\mathbf{f} - \mathbf{y}$ | `error = predict_probability(x, w, b) - y` | [76](model.py#L76) |
| $\nabla_{\mathbf{w}}J = \frac1m [X^\top(\mathbf{f}-\mathbf{y}) + \lambda\mathbf{w}]$ | `dj_dw = x.T @ error + lambda_ * w` | [79](model.py#L79) |
| $\partial J/\partial b = \frac1m\sum(f^{(i)} - y^{(i)})$ | `dj_db = np.sum(error)` | [80](model.py#L80) |
| $S_{ii} = f^{(i)}(1-f^{(i)})$ | `s = f_wb * (1 - f_wb)` | [94](model.py#L94) |
| $H = \frac1m (A^\top S A + \lambda I_{\mathbf{w}})$ | `H = (A.T * s) @ A`, `H[:-1, :-1] += lambda_ * np.eye(x.shape[1])` | [98-103](model.py#L98-L103) |
| gradient descent step | `b = b - alpha * dj_db` and `w = w - alpha * dj_dw` | [116-117](model.py#L116-L117) |
| Newton step $\boldsymbol\theta \leftarrow \boldsymbol\theta - H^{-1}\mathbf{g}$ | `step = np.linalg.solve(hessian(x, w, b, lambda_), np.append(dj_dw, dj_db))` | [139-141](model.py#L139-L141) |

`np.logaddexp(0, z)` computes $\log(e^0 + e^z) = \log(1 + e^z)$ without overflow. `(A.T * s) @ A` scales column $i$ of $A^\top$ by $s_i$, which equals $A^\top S A$ without building the $m\times m$ matrix $S$. `np.linalg.solve` is used instead of inverting $H$, because solving the system directly is faster and more accurate.

The tests check:
- Newton's method against scikit-learn's `newton-cg` solver for three penalty strengths (to `1e-10`);
- gradient descent against Newton's method (to `1e-10`);
- the cost, gradient and full Hessian against PyTorch autograd (to `1e-10`).

## Where it breaks

**1. Perfectly separable data: the weights grow forever.** If a line separates the classes with no mistakes, making the weights larger always makes every $p_i$ closer to its label, so the loss keeps falling towards 0 and there is no minimum to converge to. Even a small L2 penalty restores one.

```python
import numpy as np
from model import gradient_descent

rng = np.random.default_rng(0)
X = np.vstack([rng.normal(-2, 0.5, (50, 2)), rng.normal(2, 0.5, (50, 2))])
y = np.r_[np.zeros(50), np.ones(50)]

norms = [np.linalg.norm(gradient_descent(X, y, np.zeros(2), 0, 1.0, k, 0.0)[0])
         for k in (100, 1000, 10_000)]
print(norms)                          # [2.56, 3.57, 4.70]: about +1.1 per tenfold more steps
assert norms[0] < norms[1] < norms[2]

w_ridge, _, _, _ = gradient_descent(X, y, np.zeros(2), 0, 1.0, 10_000, 1.0)   # lambda_ = 1
print(np.linalg.norm(w_ridge))        # 1.89 and stays there
assert np.linalg.norm(w_ridge) < 2
```

**2. A curved boundary.** The decision boundary is always a straight line in the features you give it. On two concentric rings, accuracy is a coin toss. Adding $x_1^2$ and $x_2^2$ as features makes the problem linear in the new features, and accuracy reaches 100%.

```python
import numpy as np
from model import newtons_method, predict
from sklearn.datasets import make_circles

X, y = make_circles(400, noise=0.05, factor=0.5, random_state=0)
w, b, _, _ = newtons_method(X, y, np.zeros(2), 0, 20, 0.0)
plain = (predict(X, w, b) == y).mean()
print(plain)                                                  # 0.505

X_sq = np.column_stack([X, X**2])
w_sq, b_sq, _, _ = newtons_method(X_sq, y, np.zeros(4), 0, 30, 0.0)
squared = (predict(X_sq, w_sq, b_sq) == y).mean()
print(squared)                                                # 1.0
assert plain < 0.55 and squared == 1.0
```

**3. Rare positives with a 0.5 threshold: 97.4% accuracy, zero detections.** With 2.6% positives and a weak signal, no example's predicted probability reaches 0.5 (the largest is 0.30). So the model never predicts the positive class, yet its accuracy looks excellent. The probabilities are still useful: thresholding at the base rate finds 71% of positives.

```python
import numpy as np
from model import newtons_method, predict, predict_probability

rng = np.random.default_rng(0)
y = (rng.random(2000) < 0.02).astype(float)                   # about 2% positives
X = rng.normal(size=(2000, 1)) + y[:, None]                   # positives shifted by one std

w, b, _, _ = newtons_method(X, y, np.zeros(1), 0, 20, 0.0)
pred = predict(X, w, b)
print((pred == y).mean(), pred[y == 1].mean())                # 0.974 accuracy, 0.0 recall
assert pred.sum() == 0 and predict_probability(X, w, b).max() < 0.5

pred_low = predict(X, w, b, threshold=y.mean())
print(pred_low[y == 1].mean())                                # 0.71 recall
assert pred_low[y == 1].mean() > 0.7
```

**4. Squared error instead of cross-entropy: confidently wrong examples stop learning.** With cost $(f - y)^2$, the gradient with respect to $z$ is $2(f-y)\,f(1-f)$. When the model is confidently wrong ($y = 1$ but $z = -10$, so $f \approx 0.00005$) the factor $f(1-f)$ almost kills it. Cross-entropy's gradient is $f - y$, so the most wrong examples get the largest push.

```python
import numpy as np
from model import sigmoid

z, y = np.array([-10.0]), 1.0
p = sigmoid(z)
grad_ce = p - y                          # cross-entropy: dl/dz
grad_mse = 2 * (p - y) * p * (1 - p)     # squared error: dl/dz
print(grad_ce, grad_mse)                 # [-0.99995]  [-9.1e-05]: 11,000 times smaller
assert abs(grad_ce[0] / grad_mse[0]) > 10_000
```

## Common mistakes

- **"Logistic regression is a regression method."** It is a classifier. The name comes from fitting a linear model to the log-odds (the *logit*).
- **"A weight is the change in probability per unit of the feature."** It is the change in *log-odds*. Probability changes non-linearly: the same step in $z$ moves $f$ a lot near 0.5 and hardly at all near 0 or 1. $e^{w_j}$ is the factor by which the odds multiply per unit increase in $x_j$.
- **"The 0.5 threshold is part of the model."** The model outputs probabilities; the threshold is a separate decision. Pick it from the costs of each kind of mistake, as example 3 shows.
- **"Gradient descent might find a bad local minimum."** The Hessian derivation shows the cost is convex, so any minimum is the global one. The real risks are slow convergence and, on separable data, no minimum at all.
- **"The predicted probabilities are trustworthy because they are between 0 and 1."** They are calibrated only if the log-odds really are close to linear in the features. A strong penalty on big weights also pulls every probability towards the overall rate of positives.

## Further reading

- Cox, "The regression analysis of binary sequences", *Journal of the Royal Statistical Society, Series B* 20(2) (1958): the paper that introduced logistic regression as it is used today.
- Hastie, Tibshirani and Friedman, *The Elements of Statistical Learning*, 2nd edition (2009), section 4.4: logistic regression and Newton's method (iteratively reweighted least squares).
- Bishop, *Pattern Recognition and Machine Learning* (2006), section 4.3: the probabilistic derivation and the Hessian.
- Murphy, *Machine Learning: A Probabilistic Perspective* (2012), chapter 8: logistic regression and its optimisation methods.
- Nocedal and Wright, *Numerical Optimization*, 2nd edition (2006), chapters 2-3: why Newton's method converges quadratically.
