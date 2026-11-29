import numpy as np


def main():
    # Load our data set: four snacks
    # each key describes a snack: [how sweet, how crunchy], from 0 to 1
    keys = np.array([[0.6, 0.9],    # apple
                     [1.0, 0.1],    # chocolate
                     [0.1, 1.0],    # crisps
                     [0.1, 0.0]])   # soup
    values = np.array([52.0, 535.0, 536.0, 40.0])   # what each snack holds: calories per 100 g
    names = ["apple", "chocolate", "crisps", "soup"]

    # the query: what we are looking for (very sweet, not crunchy)
    query = np.array([3.0, 0.0])

    # run attention
    output, weights, scores = attention(query, keys, values)

    for i in range(keys.shape[0]):
        print(f"{names[i]:>9}: score {scores[i]:5.2f}  ->  share {weights[i]:.3f}")
    print(f"answer (a blend of the calories): {output:.1f}")


def dot(a, b):
    # Multiply matching numbers and add them up: big when a and b point the same way
    n = a.shape[0]
    total = 0
    for j in range(n):
        total += a[j] * b[j]
    return total


def softmax(scores):
    # Turn any scores into shares that are all positive and add up to 1:
    # e to the power of each score, divided by the total
    m = scores.shape[0]
    exps = np.zeros(m)
    total = 0
    for i in range(m):
        exps[i] = np.exp(scores[i])
        total += exps[i]

    weights = np.zeros(m)
    for i in range(m):
        weights[i] = exps[i] / total

    return weights


def attention(query, keys, values):
    # m is the number of items, d is the length of each key
    m = keys.shape[0]
    d = keys.shape[1]

    # Score each item: how well does its key match the query?
    # (dividing by the square root of d keeps the scores from getting too big)
    scores = np.zeros(m)
    for i in range(m):
        scores[i] = dot(query, keys[i]) / np.sqrt(d)

    # Turn the scores into shares that add up to 1
    weights = softmax(scores)

    # Blend the values: each value times its share, all added up
    output = 0
    for i in range(m):
        output += weights[i] * values[i]

    return output, weights, scores   # the blended answer, the shares, and the raw scores


if __name__ == "__main__":
    main()
