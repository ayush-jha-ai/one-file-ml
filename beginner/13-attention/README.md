# 13 · Attention

Look things up by how well they match what you want, and blend the answers by how good each match is, like asking a shop assistant for "something sweet" and being pointed mostly towards the chocolate.

![On the left, four snacks plotted by how sweet and how crunchy they are, and an arrow for what we are looking for. The arrow turns from "crunchy" towards "sweet" and grows longer. On the right, four bars show how much attention each snack gets. The tallest bar moves from crisps to apple to chocolate.](demo.gif)

## Run it

```bash
python attention.py
```

It prints:

```
    apple: score  1.27  ->  share 0.248
chocolate: score  2.12  ->  share 0.580
   crisps: score  0.21  ->  share 0.086
     soup: score  0.21  ->  share 0.086
answer (a blend of the calories): 372.7
```

We asked for "very sweet, not crunchy". Chocolate gets 58% of the attention, apple 25%, and the answer is a blend of their calories, weighted by those shares.

## The maths, one piece at a time

There is no training in this lesson. Attention is a way of looking things up, and it sits inside the large models behind tools like chatbots, where the keys, values and queries are all learned.

### 1. Keys, values and a query

Each snack has:

- a **key**: what it is about (how sweet, how crunchy) ([line 7](attention.py#L7), `keys = np.array([[0.6, 0.9],`);
- a **value**: what it holds (its calories) ([line 11](attention.py#L11), `values = np.array([52.0, 535.0, 536.0, 40.0])`).

The **query** is what we are looking for ([line 15](attention.py#L15), `query = np.array([3.0, 0.0])`): very sweet, not crunchy.

### 2. How well does each key match? The dot product

Multiply the matching parts of the query and the key, and add them up:

$$\mathbf{q} \cdot \mathbf{k} = q_1 k_1 + q_2 k_2$$

This is big when the query and the key point the same way, and small when they do not. For chocolate: $3.0 \times 1.0 + 0.0 \times 0.1 = 3.0$. For soup: $3.0 \times 0.1 + 0.0 \times 0.0 = 0.3$.

In the code: [line 30](attention.py#L30), `total += a[j] * b[j]`.

### 3. Keep the scores a sensible size

We divide each score by $\sqrt{d}$, where $d$ is how many numbers are in each key (here 2). With many numbers in each key, the dot products would get very big, and the next step would give nearly all the attention to a single item.

$$\text{score}_i = \frac{\mathbf{q} \cdot \mathbf{k}_i}{\sqrt{d}}$$

In the code: [line 60](attention.py#L60), `scores[i] = dot(query, keys[i]) / np.sqrt(d)`. Chocolate's score is $3.0 / \sqrt{2} \approx 2.12$.

### 4. Turn scores into shares: softmax

The scores can be any numbers. We want shares that are all positive and add up to 1. The *softmax* does this: raise $e$ (about 2.718) to the power of each score, then divide by the total.

$$\text{share}_i = \frac{e^{\text{score}_i}}{e^{\text{score}_1} + e^{\text{score}_2} + \dots + e^{\text{score}_m}}$$

$e$ to any power is always positive, and a bigger score always gives a bigger share. Dividing by the total makes the shares add up to 1.

In the code: [line 41](attention.py#L41), `exps[i] = np.exp(scores[i])`, and [line 46](attention.py#L46), `weights[i] = exps[i] / total`.

### 5. Blend the values

Multiply each value by its share and add them up:

$$\text{answer} = \sum_{i=1}^{m} \text{share}_i \times \text{value}_i$$

Because the shares add up to 1, the answer is a weighted average. It always lands somewhere between the smallest and the biggest value.

In the code: [line 68](attention.py#L68), `output += weights[i] * values[i]`.

### 6. Where this is used

In a language model, every word in a sentence makes its own query, key and value, all learned during training. Each word then uses attention to gather information from the other words that matter to it. In "The cat sat because it was tired", the word "it" can learn to pay most attention to "cat".

## Try it yourself

| Change | What you will see | Why |
|---|---|---|
| `query = np.array([0.0, 3.0])` (crunchy, not sweet) | Crisps get the biggest share (0.481), then apple (0.389) | Crisps and apple have the most crunch. |
| `query = np.array([10.0, 0.0])` (much more sweet) | Chocolate gets 0.941; the answer is 507.3 | A longer query makes the scores further apart, so the lookup gets sharper and is almost all chocolate. |
| `query = np.array([0.0, 0.0])` (no preference) | Every snack gets 0.250; the answer is 290.8 | Every score is 0, so attention is spread evenly and the answer is the plain average. |

## Words to know

- **Query:** what we are looking for.
- **Key:** what each item is about, used to judge the match.
- **Value:** what each item holds, which gets blended into the answer.
- **Dot product:** multiply matching numbers and add them up; big when two lists point the same way.
- **Softmax:** turns any scores into positive shares that add up to 1.
- **Attention:** scoring every item against a query and blending their values by those scores.

## Next

This is the last beginner lesson. The [advanced version](../../advanced/12-attention/) builds a full transformer block, with several attention "heads", the order of the words, and the extra layers around attention.
