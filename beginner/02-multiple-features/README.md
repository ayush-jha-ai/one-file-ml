# 02 · Linear regression (several features)

Guess a house's price from more than one fact about it, such as its size and its number of bedrooms, by giving each fact its own weight.

![On the left, four houses as dots: real price across, our guess up. They start at the bottom and rise onto the dashed line where guess equals real price. On the right, the cost falls towards 0.](demo.gif)

## Run it

```bash
python multiple_features.py
```

It prints:

```
w found by gradient descent: [150.0000,  50.0000]
b found by gradient descent:  50.0000
```

That means: price = 150 × size + 50 × bedrooms + 50. Each extra 1000 square feet adds £150k, each extra bedroom adds £50k, and every house starts at £50k.

## The maths, one piece at a time

This lesson is lesson 01 with one change: there is more than one feature. Everything else (the cost, the slopes, the steps downhill) works the same way.

### 1. Our data

Each house now has two features. We write $x_j^{(i)}$ for feature $j$ of house $i$, and $n$ for the number of features (here $n = 2$).

| house | size $x_1$ (1000s of sq ft) | bedrooms $x_2$ | price $y$ (£1000s) |
|---|---|---|---|
| 1 | 1.0 | 2 | 300 |
| 2 | 2.0 | 3 | 500 |
| 3 | 3.0 | 3 | 650 |
| 4 | 1.5 | 1 | 325 |

In the code: [line 7](multiple_features.py#L7) starts the table of features, `x_train = np.array([[1.0, 2.0],`, one row per house. [Line 11](multiple_features.py#L11) holds the prices, `y_train`.

### 2. Our guess

Each feature gets its own weight. We multiply each feature by its weight, add them all up, then add $b$:

$$f_{\mathbf{w},b}(\mathbf{x}) = w_1 x_1 + w_2 x_2 + b$$

The bold $\mathbf{w}$ means "a list of weights", one per feature. With more features you keep adding terms: $w_3 x_3$, $w_4 x_4$, and so on.

In the code: [line 36](multiple_features.py#L36) adds one feature times its weight, `f_wb += w[j] * x_i[j]`, inside a loop over the features. [Line 39](multiple_features.py#L39) adds $b$ at the end, `f_wb += b`. The weights start at 0 on [line 15](multiple_features.py#L15), `w_init = np.zeros(x_train.shape[1])`, which makes a list of zeros, one for each feature.

### 3. The cost

Exactly as in lesson 01: square each miss, add them up, divide by $2m$.

$$J(\mathbf{w},b) = \frac{1}{2m} \sum_{i=1}^{m} \left( f_{\mathbf{w},b}(\mathbf{x}^{(i)}) - y^{(i)} \right)^2$$

In the code: [line 52](multiple_features.py#L52), `cost += (f_wb - y[i]) ** 2`, and [line 54](multiple_features.py#L54), `return 1/(2*m) * cost`.

### 4. The slopes

There is now one slope for each weight. The slope for weight $w_j$ uses feature $j$, the same way the slope for $w$ in lesson 01 used the size:

$$\frac{\partial J}{\partial w_j} = \frac{1}{m} \sum_{i=1}^{m} \left( f_{\mathbf{w},b}(\mathbf{x}^{(i)}) - y^{(i)} \right) x_j^{(i)}$$

$$\frac{\partial J}{\partial b} = \frac{1}{m} \sum_{i=1}^{m} \left( f_{\mathbf{w},b}(\mathbf{x}^{(i)}) - y^{(i)} \right)$$

In the code:

- [line 70](multiple_features.py#L70) works out one house's miss, `error = f_wb - y[i]`;
- [line 74](multiple_features.py#L74) adds that miss times feature $j$ to weight $j$'s slope, `dj_dw[j] += error * x[i, j]`;
- [line 75](multiple_features.py#L75) adds the miss to $b$'s slope, `dj_db += error`;
- [lines 78 and 79](multiple_features.py#L78-L79) turn the sums into averages, `dj_dw *= 1/m`.

### 5. Step downhill, and repeat

The same update as lesson 01, but now $w$ is a whole list, and every weight moves at once:

$$w_j = w_j - \alpha \frac{\partial J}{\partial w_j} \qquad b = b - \alpha \frac{\partial J}{\partial b}$$

In the code: [line 97](multiple_features.py#L97), `w = w - alpha * dj_dw`, moves every weight in one line, because `w` and `dj_dw` are both lists of the same length. [Line 96](multiple_features.py#L96) moves $b$, `b = b - alpha * dj_db`. We take 10,000 steps of size 0.05 ([lines 19 and 20](multiple_features.py#L19-L20), `iterations = 10000` and `alpha = 5.0e-2`).

## Try it yourself

| Change | What you will see | Why |
|---|---|---|
| `iterations = 1000` | `[150.0100,  50.0175]` and `49.9355` | Close, but not quite finished. |
| `alpha = 0.2` | `[nan, nan]` and `nan` | The steps are too big and jump over the valley. |
| Predict a new house: add `print(predict(np.array([2.5, 4.0]), w_final, b_final))` at the end of `main()` | `625.0000000000002` | 150 × 2.5 + 50 × 4 + 50 = 625. The tiny extra is rounding in the computer. |
| Add a third feature, such as the age of each house, as a third column in `x_train` | Three weights are printed | The code loops over however many features there are. You will need to update the print line to show `w_final[2]`. |

## Words to know

- **Feature:** one fact about each example, such as size or bedrooms. Here we have $n = 2$.
- **Weight ($w_j$):** how much feature $j$ adds to the guess for each unit of it.
- **Bold $\mathbf{w}$ and $\mathbf{x}$:** a list of numbers, one per feature, rather than a single number.
- **Bias ($b$):** the starting amount added to every guess.
- **Multiple linear regression:** linear regression with more than one feature.

## Next

Lesson 03 shows what goes wrong when features are on very different scales, such as size in square feet (thousands) next to bedrooms (1 to 4), and how to fix it. The [advanced version](../../advanced/01-linear-regression/) covers the matrix form of these formulas.
