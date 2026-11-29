import numpy as np


def main():
    # Load our data set: the snacks from beginner lesson 13, now as matrices.
    # Each row of keys describes a snack: [how sweet, how crunchy]
    keys = np.array([[0.6, 0.9],     # apple
                     [1.0, 0.1],     # chocolate
                     [0.1, 1.0],     # crisps
                     [0.1, 0.0]])    # soup
    values = np.array([[52.0], [535.0], [536.0], [40.0]])   # calories per 100 g, one per row
    queries = np.array([[3.0, 0.0],                          # very sweet
                        [0.0, 3.0]])                         # very crunchy

    # run attention for both queries at once
    output, weights = attention(queries, keys, values)
    print(f"attention weights (one row per query):\n{np.round(weights, 3)}")
    print(f"blended answers: {np.round(output[:, 0], 1)}")

    # some transformer settings: 1 sentence of 5 tokens, each a vector of 8 numbers, 2 heads
    rng = np.random.default_rng(0)
    d_model = 8
    n_heads = 2
    x = rng.normal(size=(1, 5, d_model))
    params = init_block(d_model, n_heads, 16, rng)

    # run one transformer block, where each token may only look at itself and earlier tokens
    x_out, block_weights = transformer_block(x, params, n_heads, causal=True)
    print(f"output shape: {x_out.shape}")
    print(f"head 0, last token's attention over the 5 tokens: {np.round(block_weights[0, 0, -1], 3)}")


def softmax(z, axis=-1):
    # Turn scores into shares that add up to 1 along one axis (lesson 13), for many rows at
    # once. Taking away the biggest score first changes nothing but stops e^z overflowing.
    z = z - np.max(z, axis=axis, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=axis, keepdims=True)


def causal_mask(T):
    # A T x T table that is True where token i may NOT look at token j (j comes after i).
    # np.triu keeps the part above the diagonal: exactly the "future" positions.
    return np.triu(np.ones((T, T), dtype=bool), k=1)


def attention(Q, K, V, mask=None, scale=True):
    # Lesson 13 did one query with loops. Here every query is a row of Q, so
    # Q @ K^T gives every query's dot product with every key in one go.
    # np.swapaxes(K, -1, -2) turns K on its side even when there are extra leading
    # dimensions (sentences, heads).
    scores = Q @ np.swapaxes(K, -1, -2)              # shape (..., number of queries, number of keys)
    if scale:
        scores = scores / np.sqrt(Q.shape[-1])       # divide by sqrt(d), as in lesson 13
    if mask is not None:
        scores = np.where(mask, -np.inf, scores)     # e^-inf = 0, so masked keys get no weight
    weights = softmax(scores, axis=-1)               # each row adds up to 1

    # Blend the values: each output row is a weighted average of the rows of V
    return weights @ V, weights


def layer_norm(x, gamma, beta, eps=1e-5):
    # For each token's vector: take away its average and divide by its spread (as in
    # feature scaling, lesson 03, but per token), then scale by gamma and shift by beta.
    # eps is a tiny number that stops a division by zero.
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)
    return gamma * (x - mean) / np.sqrt(var + eps) + beta


def gelu(x):
    # A smooth version of ReLU (lesson 12 used tanh and sigmoid). This is the usual
    # tanh-based formula: 0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3)))
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3)))


def sinusoidal_positions(T, d):
    # Attention ignores word order, so add a different wave pattern to each position:
    # PE[t, 2i] = sin(t / 10000^(2i/d)),   PE[t, 2i+1] = cos(t / 10000^(2i/d))
    t = np.arange(T)[:, None]                        # positions as a column
    freq = 1 / 10000 ** (np.arange(0, d, 2) / d)     # one frequency per pair of columns
    pe = np.zeros((T, d))
    pe[:, 0::2] = np.sin(t * freq)                   # 0::2 means columns 0, 2, 4, ...
    pe[:, 1::2] = np.cos(t * freq)                   # 1::2 means columns 1, 3, 5, ...
    return pe


def dense_layer(n_in, n_out, rng):
    # Random starting weights for one layer that computes x @ W + b
    W = rng.normal(0, 1 / np.sqrt(n_in), (n_in, n_out))
    b = rng.normal(0, 0.02, n_out)
    return W, b


def init_block(d_model, n_heads, d_ff, rng):
    # All the weights of one transformer block, in a dictionary
    assert d_model % n_heads == 0                    # the heads must split d_model evenly
    params = {}
    for name in ("q", "k", "v", "o"):
        params["W" + name], params["b" + name] = dense_layer(d_model, d_model, rng)
    params["W1"], params["b1"] = dense_layer(d_model, d_ff, rng)
    params["W2"], params["b2"] = dense_layer(d_ff, d_model, rng)
    for i in (1, 2):
        params[f"ln{i}_g"] = 1 + rng.normal(0, 0.1, d_model)
        params[f"ln{i}_b"] = rng.normal(0, 0.1, d_model)
    return params


def split_heads(z, n_heads):
    # (sentences, tokens, d) -> (sentences, heads, tokens, d / heads): each head gets its
    # own slice of every token's vector. reshape cuts the last axis into pieces;
    # transpose moves the head axis in front of the token axis.
    B, T, d = z.shape
    return z.reshape(B, T, n_heads, d // n_heads).transpose(0, 2, 1, 3)


def merge_heads(z):
    # The reverse of split_heads: put each token's slices back side by side
    B, h, T, d_head = z.shape
    return z.transpose(0, 2, 1, 3).reshape(B, T, h * d_head)


def multi_head_attention(x, params, n_heads, mask=None):
    # Every token makes a query, a key and a value (learned layers, x @ W + b), split
    # into heads. Each head attends separately, then the heads are joined and mixed by Wo.
    Q = split_heads(x @ params["Wq"] + params["bq"], n_heads)
    K = split_heads(x @ params["Wk"] + params["bk"], n_heads)
    V = split_heads(x @ params["Wv"] + params["bv"], n_heads)
    heads, weights = attention(Q, K, V, mask)
    output = merge_heads(heads) @ params["Wo"] + params["bo"]
    return output, weights   # weights: shape (sentences, heads, tokens, tokens)


def transformer_block(x, params, n_heads, causal=False):
    # Pre-norm block: each part reads a normalised copy of x and ADDS its result to x
    mask = None
    if causal:
        mask = causal_mask(x.shape[1])

    # Part 1: tokens gather information from each other (attention)
    attention_out, weights = multi_head_attention(layer_norm(x, params["ln1_g"], params["ln1_b"]),
                                                  params, n_heads, mask)
    x = x + attention_out                            # residual connection 1

    # Part 2: each token is transformed on its own by a small two-layer network
    hidden = gelu(layer_norm(x, params["ln2_g"], params["ln2_b"]) @ params["W1"] + params["b1"])
    x = x + hidden @ params["W2"] + params["b2"]     # residual connection 2

    return x, weights


if __name__ == "__main__":
    main()
