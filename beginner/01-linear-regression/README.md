# 01 · Linear regression (one feature)

Teach the computer to guess the price of a house from its size, by drawing the best straight line through houses we already know the prices of.

![On the left, three houses as dots and a blue line. The line starts flat at the bottom and swings up until it passes through all three dots. On the right, the cost (how wrong the line is) drops from about 100,000 to almost 0.](demo.gif)

## Run it

```bash
python linear_regression.py
```

It prints:

```
(w,b) found by gradient descent: (200.0000, 99.9999)
```

That means: price = 200 × size + 100. A house of size 1 costs 300, size 2 costs 500, size 3 costs 700. That is exactly our data.

## The maths, one piece at a time

### 1. Our data

We know three houses. For each one we have its size (the *feature*, called $x$) and its price (the *target*, called $y$).

| house | size $x$ (1000s of square feet) | price $y$ (£1000s) |
|---|---|---|
| 1 | 1.0 | 300 |
| 2 | 2.0 | 500 |
| 3 | 3.0 | 700 |

We write $x^{(i)}$ for the size of house number $i$, and $y^{(i)}$ for its price. The letter $m$ is how many houses we have. Here $m = 3$.

In the code: [line 6](linear_regression.py#L6) holds the sizes, `x_train`, and [line 7](linear_regression.py#L7) holds the prices, `y_train`. Python counts from 0, so `x[0]` is house 1.

### 2. Our guess

Our guess for a house's price is a straight line:

$$f_{w,b}(x) = w x + b$$

- $w$ is how much the price goes up for each extra 1000 square feet.
- $b$ is the starting price: where the line crosses the price axis when the size is 0.

The whole job is to find good numbers for $w$ and $b$. We start with both at 0 ([line 12](linear_regression.py#L12), `w_init = 0`), which guesses that every house is free.

In the code: [line 35](linear_regression.py#L35), `f_wb = w * x[i] + b`.

### 3. How wrong is one guess?

For house $i$, our guess minus the real price tells us how far off we are:

$$f_{w,b}(x^{(i)}) - y^{(i)}$$

If we guessed 250 and the real price is 300, we are off by $-50$.

### 4. How wrong are we overall? (the cost)

We want one number that says how bad the line is for all the houses together. We call it the *cost*, written $J(w, b)$.

To get it, we:

1. square each miss, so a miss of $-50$ and a miss of $+50$ both count as bad (and a big miss counts much more than a small one);
2. add up the squares for all the houses;
3. divide by $m$ to get the average, and also by 2.

$$J(w,b) = \frac{1}{2m} \sum_{i=1}^{m} \left( f_{w,b}(x^{(i)}) - y^{(i)} \right)^2$$

The symbol $\sum$ (a Greek capital S, for "sum") means "add this up for every house, from $i = 1$ to $i = m$". Dividing by 2 makes the formulas in the next step tidier. It does not change which line is best.

In the code: [line 36](linear_regression.py#L36) squares one miss and adds it to the total, `cost += (f_wb - y[i]) ** 2`. [Line 39](linear_regression.py#L39) does the dividing, `return 1/(2*m) * cost`.

A perfect line has a cost of 0. Our starting line (everything free) has a cost of about 138,333.

### 5. Which way is downhill?

Imagine the cost as a hilly landscape. Every pair of numbers $(w, b)$ is a spot on the ground, and the cost is how high the ground is there. We want to walk down to the lowest point.

The *slope* tells us which way is downhill. There is one slope for $w$ and one for $b$:

$$\frac{\partial J}{\partial w} = \frac{1}{m} \sum_{i=1}^{m} \left( f_{w,b}(x^{(i)}) - y^{(i)} \right) x^{(i)}$$

$$\frac{\partial J}{\partial b} = \frac{1}{m} \sum_{i=1}^{m} \left( f_{w,b}(x^{(i)}) - y^{(i)} \right)$$

In words: the slope for $b$ is the average miss. The slope for $w$ is the average miss, with each house's miss multiplied by its size. That is because changing $w$ moves the guess for a big house more than the guess for a small house.

The symbol $\partial$ is read "partial". $\frac{\partial J}{\partial w}$ means "how much $J$ changes when we nudge only $w$". In the code these are called `dj_dw` and `dj_db`.

In the code:

- [line 55](linear_regression.py#L55) adds one house's part of the $w$ slope, `dj_dw += (f_wb - y[i]) * x[i]`;
- [line 56](linear_regression.py#L56) adds one house's part of the $b$ slope, `dj_db += f_wb - y[i]`;
- [lines 59 and 60](linear_regression.py#L59-L60) divide both sums by $m$ to make them averages, `dj_dw *= 1/m`.

### 6. Take a small step downhill

Now we move $w$ and $b$ a little way downhill. The *learning rate* $\alpha$ (the Greek letter alpha) says how big each step is.

$$w = w - \alpha \frac{\partial J}{\partial w} \qquad b = b - \alpha \frac{\partial J}{\partial b}$$

Why the minus sign? The slope points uphill. Taking it away moves us downhill.

In the code: [line 77](linear_regression.py#L77), `b = b - alpha * dj_db`, and [line 78](linear_regression.py#L78), `w = w - alpha * dj_dw`. The step size is set on [line 19](linear_regression.py#L19), `alpha = 1.0e-2`, which is 0.01.

### 7. Repeat

One step is not enough. We do steps 5 and 6 over and over: 10,000 times ([line 18](linear_regression.py#L18), `iterations = 10000`). The loop is on [line 72](linear_regression.py#L72), `for i in range(num_iters):`. This whole process is called *gradient descent*: "gradient" means slope, and "descent" means going down.

The picture at the top shows it happening. The line swings into place within about 100 steps. After that the cost keeps shrinking, but the changes are too small to see on the line. The cost axis is stretched (each mark is 100 times smaller than the one above it), so you can see those tiny changes too.

## Try it yourself

Open `linear_regression.py`, change one thing in `main()`, and run it again.

| Change | What you will see | Why |
|---|---|---|
| `iterations = 100` | `(203.2484, 90.7714)` | Not enough steps. The line is close but not finished. |
| `alpha = 0.1` and `iterations = 1000` | `(200.0000, 99.9999)` | Bigger steps reach the bottom in 1,000 steps. With `alpha = 0.01`, 1,000 steps only reach `(201.3308, 96.9749)`. |
| `alpha = 0.4` | `(nan, nan)` | Steps so big that each one jumps right over the valley and lands higher up the other side. The numbers grow until the computer gives up. `nan` means "not a number". |
| `w_init = 1000` and `b_init = -500` | `(200.0021, 99.9952)` | Starting somewhere else still leads to the same answer. It just needs a few more steps to finish. |
| Add a fourth house: size `4.0`, price `800.0` | `(170.0000, 150.0000)` | No straight line goes through all four houses now. Gradient descent finds the line that is least wrong overall. |

## Words to know

- **Feature ($x$):** what we know about each example. Here, the size of a house.
- **Target ($y$):** what we want to guess. Here, the price.
- **Training example:** one house with its size and price. We have $m = 3$ of them.
- **Model:** our rule for guessing, $f_{w,b}(x) = wx + b$.
- **Parameters ($w$ and $b$):** the numbers the computer learns. $w$ is how steep the line is; $b$ is where it starts.
- **Cost ($J$):** one number for how wrong the model is. Smaller is better.
- **Slope (gradient):** which way is uphill on the cost landscape, and how steep it is.
- **Learning rate ($\alpha$):** how big each step downhill is.
- **Iteration:** one step of gradient descent.
- **Gradient descent:** taking many small steps downhill until the cost is as small as it gets.

## Next

Lesson 02 uses more than one feature (size, bedrooms and age) to guess the price. If you want the full maths, including the exact largest learning rate that still works, see the [advanced version](../../advanced/01-linear-regression/).
