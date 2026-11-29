# one-file-ml

[![CI](https://github.com/ayush-jha-ai/one-file-ml/actions/workflows/ci.yml/badge.svg)](https://github.com/ayush-jha-ai/one-file-ml/actions/workflows/ci.yml)
[![Licence: MIT](https://img.shields.io/badge/licence-MIT-blue.svg)](LICENSE)

**Learn machine learning from scratch, one small Python file at a time.** Every lesson is one short file you can read from top to bottom, a picture of it working, and a guide that explains each piece of maths in plain words before pointing to the line of code that does it.

<table>
<tr>
<td><a href="beginner/01-linear-regression/"><img src="beginner/01-linear-regression/demo.gif" alt="A line swinging onto three houses"></a></td>
<td><a href="beginner/04-logistic-regression/"><img src="beginner/04-logistic-regression/demo.gif" alt="An S-shaped curve separating harmless and harmful tumours"></a></td>
<td><a href="beginner/05-overfitting/"><img src="beginner/05-overfitting/demo.gif" alt="A wiggly curve beside a smooth one"></a></td>
</tr>
<tr>
<td><a href="beginner/07-kmeans/"><img src="beginner/07-kmeans/demo.gif" alt="Two group centres moving to the middle of their sweets"></a></td>
<td><a href="beginner/09-decision-trees/"><img src="beginner/09-decision-trees/demo.gif" alt="A decision tree splitting cats from dogs"></a></td>
<td><a href="beginner/12-neural-networks/"><img src="beginner/12-neural-networks/demo.gif" alt="A neural network learning the XOR puzzle"></a></td>
</tr>
</table>

## Start here

You need to know a little Python (variables, `for` loops, functions) and school maths (multiplying, squaring, averages). Every other idea is explained when it first appears.

Do the lessons in order. Each one builds on the ones before it.

| # | Lesson | What you will learn | Builds on |
|---|---|---|---|
| 01 | [Linear regression (one feature)](beginner/01-linear-regression/) | Guess a house price from its size by fitting a straight line, and how gradient descent walks downhill to the best line | |
| 02 | [Linear regression (several features)](beginner/02-multiple-features/) | Use size *and* bedrooms, with one weight for each | 01 |
| 03 | [Feature scaling](beginner/03-feature-scaling/) | Why features of very different sizes make learning crawl, and the fix | 02 |
| 04 | [Logistic regression](beginner/04-logistic-regression/) | Answer yes-or-no questions with a chance between 0 and 1 | 01 |
| 05 | [Overfitting and regularisation](beginner/05-overfitting/) | When a model copies the noise in its data, and how a penalty stops it | 02 |
| 06 | [k-nearest neighbours](beginner/06-knn/) | Name a new thing by the things most like it | |
| 07 | [k-means clustering](beginner/07-kmeans/) | Sort things into groups with no labels at all | 06 |
| 08 | [PCA](beginner/08-pca/) | Find the most useful direction to describe data with fewer numbers | |
| 09 | [Decision trees](beginner/09-decision-trees/) | Guess by asking a short list of yes-or-no questions | |
| 10 | [Random forests](beginner/10-random-forests/) | Ask many slightly different trees and take a vote | 09 |
| 11 | [Gradient boosting](beginner/11-gradient-boosting/) | Add tiny trees one by one, each fixing what is still wrong | 01, 09 |
| 12 | [Neural networks](beginner/12-neural-networks/) | Join yes-or-no units into layers, and train them with backpropagation | 04 |
| 13 | [Attention](beginner/13-attention/) | Look things up by how well they match, the idea inside modern language models | 12 |

## How each lesson works

Every lesson folder has:

- **one Python file** (for example `linear_regression.py`). `main()` comes first, so you see the whole story: the data, the starting values, the settings, the training and the result. The functions below it each do one job, in the order they build on each other. Loops are written out in full, so every line matches one piece of the maths.
- **a README** with: the big idea in one sentence, the animation, the maths one piece at a time (words, then the formula, then a link to the exact line of code), "Try it yourself" changes with what will happen, and a list of words to know.
- **`animate.py`**, which makes the animation from the same code.
- **a test file** that checks the lesson's answer against a well-known library (scikit-learn or PyTorch).

## Run a lesson

```bash
git clone https://github.com/ayush-jha-ai/one-file-ml.git
cd one-file-ml
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

cd beginner/01-linear-regression
python linear_regression.py
```

It prints `(w,b) found by gradient descent: (200.0000, 99.9999)`. Then open the file, change a number in `main()`, and run it again. Each README's "Try it yourself" section tells you what to try and what you should see.

## Going further: the advanced versions

When you have finished the lessons, each idea has an advanced version with the full maths, faster code that works on whole tables of numbers at once, and a section on where the method breaks:

[linear regression](advanced/01-linear-regression/) · [logistic regression](advanced/02-logistic-regression/) · [L1 and L2 regularisation](advanced/03-regularisation/) · [bias and variance](advanced/04-bias-variance/) · [k-nearest neighbours](advanced/05-knn/) · [k-means](advanced/06-kmeans/) · [PCA](advanced/07-pca/) · [decision trees](advanced/08-decision-trees/) · [random forests](advanced/09-random-forests/) · [gradient boosting](advanced/10-gradient-boosting/) · [neural networks and backpropagation](advanced/11-neural-networks/) · [a transformer block](advanced/12-attention/)

## How it stays correct

- Every lesson's answer is checked against scikit-learn or PyTorch by its test file. For example, lesson 04 finds the same $w$ and $b$ as scikit-learn's logistic regression, and lesson 11 matches scikit-learn's gradient boosting to 10 decimal places.
- Every "line N" link in every README is checked automatically: the line must contain the code the README quotes.
- Every number in a "Try it yourself" table came from running the code.
- `make test` runs all of these checks, and CI runs them on every change.

## Why this exists

Most machine learning material either stops at the maths or hides it inside a library call. Here, every formula points at the line of code that does it, and every line of code is plain enough to follow with a pencil. If a lesson is confusing anywhere, that is a bug: please open an issue.

## Contributing

Corrections, clearer explanations, new "Try it yourself" ideas and translations are all welcome. [CONTRIBUTING.md](CONTRIBUTING.md) has the template and the checks.

MIT licence. See [LICENSE](LICENSE).
