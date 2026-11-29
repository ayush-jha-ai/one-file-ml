# 05 · Overfitting and regularisation

A model with too much freedom copies the random wobbles in its data and then makes worse guesses on new data. Adding a small penalty for big weights keeps it sensible.

![Two panels with the same five training days (filled dots) and four new days (empty circles). On the left, with no penalty, the curve bends wildly to pass exactly through every filled dot and misses the empty circles. On the right, with a penalty, the curve stays smooth and passes close to the empty circles.](demo.gif)

## Run it

```bash
python overfitting.py
```

It prints:

```
lambda_ = 0.0: w = [ 0.62 -3.85 -0.07  4.2 ], b = 0.40
    cost on training days: 0.0000    cost on new days: 0.1016
lambda_ = 0.1: w = [ 0.47 -0.16  0.08  0.89], b = -0.04
    cost on training days: 0.0359    cost on new days: 0.0163
```

With no penalty, the model is perfect on the days it trained on (cost 0) but worse on new days. With a small penalty it is a little worse on the training days and six times better on new days.

## The maths, one piece at a time

### 1. Our data

On five days we wrote down how much warmer than usual it was ($x$, from $-1$ to $+1$) and how many extra ice creams were sold ($y$, in hundreds). The real pattern is a gentle straight line, but every measurement has a small random wobble.

We also have four *new* days that the model never trains on. They let us check whether the model has learned the real pattern or the wobbles.

In the code: [line 6](overfitting.py#L6) holds the training days, `x_train`, and [line 7](overfitting.py#L7) the ice creams, `y_train`.

### 2. Giving the model room to bend

A straight line can only be straight. To let the model bend, we give it extra features made from $x$: $x^2$, $x^3$ and $x^4$. Then it is lesson 02's model with four features:

$$f_{\mathbf{w},b}(x) = w_1 x + w_2 x^2 + w_3 x^3 + w_4 x^4 + b$$

In the code: [line 49](overfitting.py#L49) builds the features, `x_poly[i, j] = x[i] ** (j + 1)`, where `**` means "to the power of". The highest power is set on [line 14](overfitting.py#L14), `degree = 4`.

### 3. Overfitting

With five weights and only five days, the curve can pass exactly through every training point. The cost on those days is 0. But to do that, it has to twist, with big weights like $-3.85$ and $4.2$ that push in opposite directions. Between the training days the curve swings far away from the real pattern, so its guesses for new days are poor.

This is *overfitting*: learning the noise instead of the pattern.

### 4. The penalty for big weights

To stop the twisting, we add a second part to the cost: the sum of the squared weights, times a number $\lambda$ (the Greek letter lambda).

$$J(\mathbf{w},b) = \frac{1}{2m} \sum_{i=1}^{m} \left( f_{\mathbf{w},b}(x^{(i)}) - y^{(i)} \right)^2 + \frac{\lambda}{2m} \sum_{j=1}^{n} w_j^2$$

The first part says "fit the data". The second says "keep the weights small". $\lambda$ decides how much the second part matters. $b$ is not included, because it only moves the whole curve up or down.

In the code:

- [line 76](overfitting.py#L76) adds up the squared misses as before, `cost += (f_wb - y[i]) ** 2`;
- [line 82](overfitting.py#L82) adds up the squared weights, `penalty += w[j] ** 2`;
- [line 83](overfitting.py#L83) multiplies by $\frac{\lambda}{2m}$, `penalty = lambda_/(2*m) * penalty`;
- [line 85](overfitting.py#L85) adds the two parts, `return cost + penalty`.

The code writes `lambda_` with an underscore because `lambda` already means something else in Python.

### 5. The slopes with the penalty

The penalty adds one extra piece to each weight's slope:

$$\frac{\partial J}{\partial w_j} = \frac{1}{m} \sum_{i=1}^{m} \left( f_{\mathbf{w},b}(x^{(i)}) - y^{(i)} \right) x_j^{(i)} + \frac{\lambda}{m} w_j$$

That extra piece, $\frac{\lambda}{m} w_j$, always pulls the weight back towards 0. The bigger the weight, the harder the pull.

In the code: [line 102](overfitting.py#L102) is lesson 02's part, `dj_dw[j] += error * x[i, j]`, and [line 111](overfitting.py#L111) adds the pull towards 0, `dj_dw[j] += lambda_/m * w[j]`.

### 6. Comparing with and without

`main()` trains the model twice, once with $\lambda = 0$ (no penalty) and once with $\lambda = 0.1$ ([line 27](overfitting.py#L27), `lambda_values = [0.0, 0.1]`). Then it checks both on the new days. The penalty makes the weights much smaller (the biggest goes from 4.2 to 0.89), and the guesses for new days get six times better.

## Try it yourself

| Change | What you will see | Why |
|---|---|---|
| `lambda_values = [0.0, 0.1, 1.0, 10.0]` | With 1.0: new-days cost 0.0151. With 10.0: 0.0339 | A bit more penalty helps a little more. Too much squashes every weight towards 0, and the curve goes almost flat (*underfitting*). |
| `degree = 1` | New-days cost 0.0021, the best of all | The real pattern is a straight line, so a straight line is the right amount of freedom. |
| `alpha = 1.5` | `nan` everywhere | Too big a step, as in lesson 01. (`alpha = 0.8` still works here: the safe limit depends on the data.) |

## Words to know

- **Overfitting:** fitting the training data so closely that the model copies its random wobbles, and does worse on new data.
- **Underfitting:** a model too simple, or too held back, to follow the real pattern.
- **Training data:** the examples the model learns from.
- **New (test) data:** examples kept aside to check the model fairly.
- **Polynomial features:** $x$, $x^2$, $x^3$ and so on, which let a straight-line model bend.
- **Regularisation:** adding a penalty to the cost to keep the model simple.
- **$\lambda$ (lambda):** how strong the penalty is.

## Next

Lesson 06 is a completely different kind of model, with no weights and no gradient descent. The advanced versions cover [another kind of penalty that sets weights to exactly 0](../../advanced/03-regularisation/) and [the exact maths of bias and variance](../../advanced/04-bias-variance/).
