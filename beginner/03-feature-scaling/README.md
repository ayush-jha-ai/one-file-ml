# 03 · Feature scaling

Help gradient descent find the answer quickly by putting every feature on a similar scale, so a size of 2,000 square feet does not drown out 3 bedrooms.

![Two cost curves for the same houses. The orange curve (raw features) drops a little and then stays flat at about 1,000. The blue curve (scaled features) falls all the way towards 0 within a few hundred steps.](demo.gif)

## Run it

```bash
python feature_scaling.py
```

It prints:

```
cost after 1000 steps, raw features:     1062.3852
cost after 1000 steps, scaled features:     0.0000
predicted price of a 2500 square foot, 4 bedroom house: £ 625.0k
```

Same houses, same number of steps. With raw features the cost is still over 1,000. With scaled features it reaches 0.

## The maths, one piece at a time

### 1. What goes wrong

These are lesson 02's houses, but now size is measured in square feet: 1,000 to 3,000. Bedrooms are still 1 to 3.

Remember that the slope for each weight uses its own feature ([lesson 02](../02-multiple-features/)). The size numbers are about 1,000 times bigger than the bedroom numbers, so the size weight's slope is about 1,000 times steeper. To stop the size weight jumping too far, the step size $\alpha$ has to be tiny: 0.0000001 ([line 23](feature_scaling.py#L23), `alpha_raw = 1.0e-7`). But with steps that tiny, the bedroom weight hardly moves at all. Gradient descent gets stuck crawling.

### 2. The average of each feature

The fix is to change every feature so it is centred on 0 and spread out by about 1. First, find each feature's average, called $\mu$ (the Greek letter mu):

$$\mu_j = \frac{1}{m} \sum_{i=1}^{m} x_j^{(i)}$$

In the code: [line 51](feature_scaling.py#L51) adds up the feature, `mu[j] += x[i, j]`, and [line 52](feature_scaling.py#L52) divides by $m$, `mu[j] *= 1/m`. For our houses, the average size is 1,875 square feet and the average number of bedrooms is 2.25.

### 3. How spread out each feature is

Next, find how far a typical value sits from the average. This is the *standard deviation*, called $\sigma$ (the Greek letter sigma). Square each distance from the average, take the average of those, then take the square root:

$$\sigma_j = \sqrt{\frac{1}{m} \sum_{i=1}^{m} \left( x_j^{(i)} - \mu_j \right)^2}$$

In the code: [line 58](feature_scaling.py#L58), `sigma[j] += (x[i, j] - mu[j]) ** 2`, and [line 59](feature_scaling.py#L59), `sigma[j] = np.sqrt(sigma[j] / m)`. For our houses, sizes spread by about 740 square feet and bedrooms by about 0.83.

### 4. Scale every value

Take away the average, then divide by the spread:

$$x_j^{(i)} \leftarrow \frac{x_j^{(i)} - \mu_j}{\sigma_j}$$

Now a scaled value of 0 means "average", $+1$ means "one typical spread above average" and $-1$ means "one typical spread below". Both features are on the same scale, so one step size suits both. This is called *z-score normalisation*.

In the code: [line 65](feature_scaling.py#L65), `x_norm[i, j] = (x[i, j] - mu[j]) / sigma[j]`.

After this, gradient descent is exactly lesson 02's, with a step size a million times bigger ([line 24](feature_scaling.py#L24), `alpha_scaled = 1.0e-1`).

### 5. Scale new houses the same way

The model learned on scaled numbers, so a new house must be scaled with the *same* $\mu$ and $\sigma$ before we predict its price.

In the code: [line 37](feature_scaling.py#L37), `x_house_norm = (x_house - mu) / sigma`. The answer, £625k, is the same as lesson 02's. Scaling changes how quickly we find the answer, not the answer.

## Try it yourself

| Change | What you will see | Why |
|---|---|---|
| `iterations = 100000` (it takes a while) | Raw cost still about 1,052 | Even 100 times more steps barely help the raw features. |
| `alpha_raw = 5.0e-7` | A raw cost of about 58,000,000,000,000,000,000,000,000,000,000 | A slightly bigger step makes the size weight jump over the valley, again and again. |
| `alpha_scaled = 1.0` | Still a cost of `0.0000` | Scaled features can take much bigger steps safely. |
| `alpha_scaled = 1.5` | A cost of `inf` (infinity) | Even scaled features have a limit. The numbers grow too big for the computer to store. |

## Words to know

- **Scale (of a feature):** how big its numbers are, such as thousands or single digits.
- **Mean ($\mu$):** the average of a feature.
- **Standard deviation ($\sigma$):** how far a typical value sits from the mean.
- **Z-score normalisation:** taking away the mean and dividing by the standard deviation, so every feature is centred on 0 with a spread of 1.
- **Feature scaling:** any method for putting features on a similar scale.

## Next

Lesson 04 changes the question from "how much?" to "yes or no?" The [advanced version of lesson 01](../../advanced/01-linear-regression/) shows why lopsided features make gradient descent zig-zag.
