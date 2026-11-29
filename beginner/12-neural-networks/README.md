# 12 · Neural networks

Join several small yes-or-no units (lesson 04's logistic regression) into layers, so together they can learn patterns that one unit alone never could.

![A square with the four switch settings at its corners: (0,0) and (1,1) should give 0 (blue), and (0,1) and (1,0) should give 1 (red). The colours show what the network answers everywhere. It starts as a vague blur, then forms a red band from top-left to bottom-right between two blue corners.](demo.gif)

## Run it

```bash
python neural_network.py
```

It prints:

```
cost after 10000 steps: 0.0009
    switches [0. 0.]: network says 0.001, answer 0
    switches [0. 1.]: network says 1.000, answer 1
    switches [1. 0.]: network says 0.999, answer 1
    switches [1. 1.]: network says 0.001, answer 0
```

## The maths, one piece at a time

### 1. The puzzle

Two switches, A and B. The answer is 1 when exactly one switch is on, and 0 when both are off or both are on. This is called *XOR* ("exclusive or").

| A | B | answer |
|---|---|---|
| 0 | 0 | 0 |
| 0 | 1 | 1 |
| 1 | 0 | 1 |
| 1 | 1 | 0 |

Lesson 04's model draws one straight line between "yes" and "no". Look at the square in the picture: no single straight line can put both red corners on one side and both blue corners on the other. Try setting `hidden_units = 1` to see one unit fail.

### 2. A neuron

A *neuron* is lesson 04's model: multiply each input by a weight, add them up with a starting value, then squash with the sigmoid ([line 39](neural_network.py#L39), `return 1 / (1 + np.exp(-z))`).

$$a = g(w_1 x_1 + w_2 x_2 + b)$$

### 3. Layer 1: three neurons look at the switches

We use three hidden neurons ([line 17](neural_network.py#L17), `hidden_units = 3`). Neuron $j$ has its own weights $W1_{1j}$ and $W1_{2j}$, and its own starting value $b1_j$:

$$a1_j = g\left( W1_{1j} x_1 + W1_{2j} x_2 + b1_j \right)$$

They are called *hidden* because we never see their answers directly.

In the code: [line 52](neural_network.py#L52) adds up input times weight, `z += W1[k, j] * x_i[k]`, and [line 53](neural_network.py#L53) squashes it, `a1[j] = sigmoid(z)`.

### 4. Layer 2: one neuron looks at the hidden neurons

The output neuron does the same thing, but its inputs are the three hidden neurons' answers:

$$f = g\left( W2_1 a1_1 + W2_2 a1_2 + W2_3 a1_3 + b2 \right)$$

In the code: [line 58](neural_network.py#L58), `z += W2[j] * a1[j]`, and [line 59](neural_network.py#L59), `f_wb = sigmoid(z)`.

Each hidden neuron draws one straight line. The output neuron combines their answers, for example "on the right side of line 1 AND on the left side of line 2". That is how the network makes the red band.

### 5. The cost

The same "surprise" cost as lesson 04 ([line 72](neural_network.py#L72), `cost += -y[i] * np.log(f_wb) - (1 - y[i]) * np.log(1 - f_wb)`).

### 6. Backpropagation: passing the blame backwards

To use gradient descent we need a slope for every weight. We start at the output and work backwards.

**The output neuron's error** is the same as in lesson 04: guess minus answer.

$$\text{error2} = f - y$$

In the code: [line 93](neural_network.py#L93), `error2 = f_wb - y[i]`. The output weights' slopes are this error times what came in, just like lesson 04 ([line 95](neural_network.py#L95), `dj_dW2[j] += error2 * a1[j]`).

**Each hidden neuron's error** is its share of the blame. It gets more blame if its weight to the output, $W2_j$, is big (it had a big effect on the answer). It also gets more blame if it was in the middle of its S-curve, where a small change makes a big difference. That "how much could it change" part is $a1_j(1 - a1_j)$, the slope of the sigmoid.

$$\text{error1}_j = \text{error2} \times W2_j \times a1_j (1 - a1_j)$$

In the code: [line 101](neural_network.py#L101), `error1 = error2 * W2[j] * a1[j] * (1 - a1[j])`. Then each hidden weight's slope is that neuron's error times its input ([line 103](neural_network.py#L103), `dj_dW1[k, j] += error1 * x[i, k]`).

This step-by-step passing of blame, from the answer back through the layers, is called *backpropagation*. It is the chain rule from maths, applied one layer at a time.

### 7. Step downhill, and repeat

Every weight takes a step downhill, as in every lesson so far: [line 127](neural_network.py#L127), `W1 = W1 - alpha * dj_dW1`, and [line 129](neural_network.py#L129), `W2 = W2 - alpha * dj_dW2`. We take 10,000 steps of size 1.0 ([lines 25 and 26](neural_network.py#L25-L26), `iterations = 10000` and `alpha = 1.0`).

### 8. Why random starting weights?

The weights start as small random numbers ([line 19](neural_network.py#L19), `W1_init = rng.normal(0, 1, (2, hidden_units))`). If all three hidden neurons started the same, they would get exactly the same blame at every step and stay identical forever. Three copies of one neuron are no better than one neuron.

## Try it yourself

| Change | What you will see | Why |
|---|---|---|
| `hidden_units = 1` | Cost stuck at about 0.48. The answers are 0.001, 0.666, 0.666 and 0.667 | One hidden neuron can only draw one line, and XOR needs two. |
| Start every weight the same: `W1_init = np.full((2, hidden_units), 0.5)` and `W2_init = np.full(hidden_units, 0.5)` | Cost stuck at about 0.48 | The three neurons stay identical (every weight ends up as 8.482), so the network behaves like `hidden_units = 1`. |
| `iterations = 1000` | Cost 0.0140 | Already right, just less sure: 0.013, 0.993, 0.980 and 0.015. |

## Words to know

- **Neuron:** one unit that multiplies its inputs by weights, adds them up and squashes the result.
- **Layer:** a group of neurons that all look at the same inputs.
- **Hidden layer:** a layer between the inputs and the output.
- **XOR:** "one or the other, but not both".
- **Backpropagation:** working out every weight's slope by passing the error backwards, layer by layer.
- **Chain rule:** the maths rule for slopes of functions inside functions, which backpropagation uses.

## Next

Lesson 13 shows attention, the building block of modern language models. The [advanced version](../../advanced/11-neural-networks/) builds backpropagation for any calculation, then for whole layers at once with matrices.
