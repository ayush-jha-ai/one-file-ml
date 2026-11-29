# 04 · Logistic regression

Answer a yes-or-no question, such as "is this tumour harmful?", by turning a straight-line guess into a chance between 0 and 1.

![On the left, six tumours: three harmless ones at the bottom (0) and three harmful ones at the top (1). An S-shaped curve starts flat at 0.5 and tilts until it rises from near 0 on the left to near 1 on the right. On the right, the cost falls and levels off.](demo.gif)

## Run it

```bash
python logistic_regression.py
```

It prints:

```
(w,b) found by gradient descent: (  2.4280, -4.2491)
tumour of 0.5 cm: chance it is harmful = 0.05
tumour of 1.0 cm: chance it is harmful = 0.14
tumour of 1.5 cm: chance it is harmful = 0.35
tumour of 2.0 cm: chance it is harmful = 0.65
tumour of 2.5 cm: chance it is harmful = 0.86
tumour of 3.0 cm: chance it is harmful = 0.95
```

Bigger tumours are more likely to be harmful. The model is not certain about any of them, because our data has a small harmful tumour (1.5 cm) and a bigger harmless one (2.0 cm).

## The maths, one piece at a time

### 1. Our data

Each tumour has one feature, its size $x$, and a label $y$: 1 means harmful, 0 means harmless.

In the code: [line 6](logistic_regression.py#L6) holds the sizes, `x_train`, and [line 7](logistic_regression.py#L7) holds the labels, `y_train`.

### 2. Why a straight line is not enough

Lesson 01's guess, $wx + b$, can be any number: $-3$, or 250. But a chance must be between 0 and 1. We need a way to squash any number into that range.

### 3. The sigmoid: squashing to between 0 and 1

The *sigmoid* function takes any number $z$ and squashes it:

$$g(z) = \frac{1}{1 + e^{-z}}$$

- When $z$ is big and positive, $e^{-z}$ is tiny, so $g(z)$ is nearly 1.
- When $z$ is big and negative, $e^{-z}$ is huge, so $g(z)$ is nearly 0.
- When $z = 0$, $g(z) = \frac{1}{2} = 0.5$.

$e$ is a special number, about 2.718. You do not need to know why; it makes the S-shape smooth.

In the code: [line 31](logistic_regression.py#L31), `return 1 / (1 + np.exp(-z))`.

### 4. Our guess

First make a straight-line guess, then squash it:

$$f_{w,b}(x) = g(wx + b)$$

The answer is the chance that the tumour is harmful. If it is 0.5 or more, we say "harmful". With our answer, that happens for tumours bigger than 1.75 cm, because that is where $wx + b = 0$.

In the code: [line 59](logistic_regression.py#L59), `f_wb = sigmoid(w * x[i] + b)`.

### 5. A new cost: how surprised are we?

Squared error from lesson 01 does not work well with the sigmoid. Instead, we measure how *surprised* the model is by the real answer:

- If the tumour is harmful ($y = 1$) and we said a chance of $f$, the surprise is $-\log(f)$. If $f$ is near 1, the surprise is near 0. If $f$ is near 0, the surprise is huge.
- If it is harmless ($y = 0$), the surprise is $-\log(1 - f)$.

Both cases fit in one formula, because one of the two parts is always multiplied by 0:

$$J(w,b) = \frac{1}{m} \sum_{i=1}^{m} \left[ -y^{(i)} \log\left(f_{w,b}(x^{(i)})\right) - \left(1 - y^{(i)}\right) \log\left(1 - f_{w,b}(x^{(i)})\right) \right]$$

$\log$ is the "logarithm". All you need to know is that $\log(1) = 0$, and $\log$ of a number near 0 is a big negative number, so $-\log$ of it is big.

In the code: [line 43](logistic_regression.py#L43), `cost += -y[i] * np.log(f_wb) - (1 - y[i]) * np.log(1 - f_wb)`, and [line 45](logistic_regression.py#L45), `return 1/m * cost`.

### 6. The slopes look just like lesson 01's

With this cost, the slopes come out in exactly the same form as linear regression's. The only difference is that $f$ now goes through the sigmoid:

$$\frac{\partial J}{\partial w} = \frac{1}{m} \sum_{i=1}^{m} \left( f_{w,b}(x^{(i)}) - y^{(i)} \right) x^{(i)} \qquad \frac{\partial J}{\partial b} = \frac{1}{m} \sum_{i=1}^{m} \left( f_{w,b}(x^{(i)}) - y^{(i)} \right)$$

This is not luck. The "surprise" cost was chosen partly because it makes the slopes this simple.

In the code: [line 60](logistic_regression.py#L60), `dj_dw += (f_wb - y[i]) * x[i]`, [line 61](logistic_regression.py#L61), `dj_db += f_wb - y[i]`, and [lines 64 and 65](logistic_regression.py#L64-L65), `dj_dw *= 1/m`.

### 7. Step downhill, and repeat

Exactly as before: [line 82](logistic_regression.py#L82), `w = w - alpha * dj_dw`, and [line 81](logistic_regression.py#L81), `b = b - alpha * dj_db`, 10,000 times with a step of 0.1 ([lines 14 and 15](logistic_regression.py#L14-L15), `iterations = 10000` and `alpha = 1.0e-1`).

## Try it yourself

| Change | What you will see | Why |
|---|---|---|
| `iterations = 1000` | `(  2.0276, -3.4789)` | Not finished. The chances are a little less sure. |
| `alpha = 5` | `(  2.7716, -6.1531)`, a worse cost | The steps are so big that gradient descent bounces around the bottom and never settles. |
| Make the data perfectly separable: `y_train = np.array([0, 0, 0, 1, 1, 1])` | `w` about 7.7. With `iterations = 100000`, about 15.8 | If a line can split the classes perfectly, making $w$ bigger always makes the model more sure, so $w$ keeps growing forever. |
| Add a new tumour size to the print loop, such as `0.1` | A chance of about 0.02 | Very small tumours are very likely harmless. |

## Words to know

- **Classification:** answering a question with a category, such as yes or no.
- **Label ($y$):** the right answer for an example, here 1 (harmful) or 0 (harmless).
- **Sigmoid ($g$):** a function that squashes any number into the range 0 to 1, in an S-shape.
- **Probability (chance):** a number from 0 (never) to 1 (certain).
- **Decision boundary:** where the chance is exactly 0.5. Here, a size of 1.75 cm.
- **Log loss:** the "surprise" cost used for yes-or-no questions.

## Next

Lesson 05 shows what happens when a model has too much freedom and starts copying the noise in its data. The [advanced version](../../advanced/02-logistic-regression/) covers where the log loss comes from and a much faster method, Newton's method.
