# 08 · PCA (principal component analysis)

Describe each example with fewer numbers by finding the direction in which the data is most spread out, like describing children by one "overall size" number instead of both height and arm span.

![On the left, six children plotted by height and arm span, and a line through the middle that sweeps round in a half circle. Short lines join each child to the line. On the right, the spread of the children along the line, which rises to a peak at 51 degrees and then falls.](demo.gif)

## Run it

```bash
python pca.py
```

It prints:

```
best direction: 51 degrees, which is (0.6293, 0.7771)
one number per child keeps 99.2% of the spread
each child as one number: [-0.133  0.011  0.028  0.187 -0.211  0.117]
```

Tall children have long arms, so height and arm span mostly tell us the same thing. One number per child, their position along the 51 degree line, keeps 99.2% of the information.

## The maths, one piece at a time

Like lesson 07, there are no labels. PCA only looks at the features.

### 1. Our data

Six children, each with a height and an arm span in metres ([line 7](pca.py#L7), `x_train = np.array([[1.30, 1.28],`).

### 2. Move the middle to (0, 0)

First, find the average child, then take that average away from every child. Now the middle of the data sits at (0, 0), which makes the next steps simpler.

$$\mathbf{x}^{(i)} \leftarrow \mathbf{x}^{(i)} - \frac{1}{m} \sum_{l=1}^{m} \mathbf{x}^{(l)}$$

In the code: [line 44](pca.py#L44) adds up all the children, `mean += x[i]`, [line 45](pca.py#L45) divides by $m$, `mean *= 1/m`, and [line 50](pca.py#L50) takes the average away, `x_centred[i] = x[i] - mean`.

### 3. A direction

A direction is an arrow one unit long. For an angle $\theta$ (the Greek letter theta), measured anticlockwise from the "height" axis, the arrow is:

$$\mathbf{u} = (\cos\theta, \ \sin\theta)$$

$\cos$ and $\sin$ are the two buttons on a calculator that turn an angle into the across and up parts of a one-unit arrow.

In the code: [line 95](pca.py#L95), `direction = np.array([np.cos(radians), np.sin(radians)])`. Computers measure angles in *radians* instead of degrees, so the line before it converts them.

### 4. Each child's position along the direction

To find where a child sits along the arrow, multiply matching parts and add them up. This is called the *dot product*:

$$z^{(i)} = x_1^{(i)} u_1 + x_2^{(i)} u_2$$

Think of shining a torch from the side: $z$ is where the child's shadow falls on the line. The short orange lines in the animation join each child to their shadow.

In the code: [line 63](pca.py#L63), `positions[i] = x[i, 0] * direction[0] + x[i, 1] * direction[1]`.

### 5. How spread out are the shadows?

If the shadows are far apart, the line keeps the differences between children. If they bunch up, it loses them. We measure the spread as the average squared distance from the middle (0), called the *variance*:

$$\text{spread} = \frac{1}{m} \sum_{i=1}^{m} \left( z^{(i)} \right)^2$$

In the code: [line 76](pca.py#L76), `total += values[i] ** 2`, and [line 78](pca.py#L78), `return 1/m * total`.

### 6. Try every angle and keep the widest

We try all 180 angles from 0 to 179 degrees ([line 19](pca.py#L19), `number_of_angles = 180`), work out the spread for each ([line 98](pca.py#L98), `spread = variance(project(x, direction))`), and keep the biggest ([line 102](pca.py#L102), `if spread > best_spread:`). We only need half a circle, because a line at 231 degrees is the same line as one at 51.

The best direction is called the *first principal component*.

### 7. How much did we keep?

Compare the spread along the best line with the total spread of the data (height spread plus arm span spread). Here it is 99.2%.

In the code: [line 26](pca.py#L26), `kept = spread_history[best_angle] / total_spread`.

## Try it yourself

| Change | What you will see | Why |
|---|---|---|
| Measure height in centimetres: multiply the first column of `x_train` by 100 | Best direction: 1 degree | The height numbers are now 100 times bigger, so their spread drowns out arm span. Like lesson 03, PCA needs features on similar scales. |
| `number_of_angles = 45` | Best direction: 44 degrees | It only tried angles up to 44, so it missed 51. |
| Make arm span unrelated to height, for example `[1.30, 1.50], [1.38, 1.25], [1.42, 1.45], [1.50, 1.30], [1.25, 1.40], [1.45, 1.35]` | Only about 74% kept | When the two features tell different stories, one number cannot capture both. |

## Words to know

- **Centring:** taking the average away, so the middle of the data is at 0.
- **Direction:** an arrow one unit long, set by an angle.
- **Projection (shadow):** where an example lands when you drop it straight onto a line.
- **Variance (spread):** the average squared distance from the middle.
- **Principal component:** the direction with the most spread.
- **Dimensionality reduction:** describing each example with fewer numbers.

## Next

Lesson 09 answers questions by asking a short series of yes-or-no questions. The [advanced version](../../advanced/07-pca/) finds the best direction exactly, with no angle-by-angle search, using eigenvectors.
