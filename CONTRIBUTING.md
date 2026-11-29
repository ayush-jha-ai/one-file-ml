# Contributing

Thank you for helping. This repo is for complete beginners first, so clarity beats cleverness every time. If a lesson confused you, that is worth an issue on its own. This page is the complete checklist; `make all` checks most of it automatically.

## Kinds of contribution

- **A clearer explanation** in a beginner lesson. If you had to read something twice, others will too.
- **A new "Try it yourself" row:** a change to `main()`, what it prints, and why. The printout must come from running the code.
- **A new beginner lesson.** Open an issue first, with a paragraph on why it belongs in the learning path and where.
- **A translation** of a lesson README, in `translations/<language-code>/<lesson-folder>.md`. Keep code blocks, formulas and line links unchanged.
- **Improvements to the advanced versions** in `advanced/`.
- **A correction.** A wrong formula, number or link takes priority over everything else.

## Setting up

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
make all          # ruff, every test, and every animation
```

## Beginner lessons

A lesson lives in `beginner/NN-short-name/` (two digits, lower case, hyphens) and contains exactly these files:

| File | What it is |
|---|---|
| `<topic>.py`, for example `linear_regression.py` | the lesson code |
| `test_<topic>.py` | checks, kept out of the lesson so the lesson stays easy to read |
| `animate.py` | makes `demo.gif` from the lesson's own functions |
| `demo.gif` | the animation |
| `README.md` | the explanation |

### The lesson code

Copy the shape of [`beginner/01-linear-regression/linear_regression.py`](beginner/01-linear-regression/linear_regression.py).

- `import numpy as np` only.
- `main()` comes first, straight after the import, so the reader sees the whole story before the details. Its blocks, each with a short comment:
  - `# Load our data set`: 3 to 6 hand-written examples, each line with an inline comment saying what it is (`#features`, `#target value`);
  - `# initialize parameters`;
  - the settings block (`# some gradient descent settings`, or `# some k-NN settings`, and so on);
  - `# run ...`, unpacking every return value;
  - an f-string `print` of the result.
- Helper functions below `main()`, one job each, in the order they build on each other: for example `cost_function`, `gradient_function`, `gradient_descent`.
- Names: `x_train`, `y_train`, `x`, `y`, `w`, `b`, `w_init`, `b_init`, `w_final`, `b_final`, `m = x.shape[0]`, `f_wb`, `dj_dw`, `dj_db`, `alpha`, `iterations`, `cost_history`, `parameters_history`.
- Explicit `for i in range(m):` loops. No vectorising in the main version. A vectorised version may follow as a clearly labelled extra.
- Add with `+=`, then scale afterwards (`dj_dw *= 1/m`), so each line matches one piece of the formula. Write updates exactly like the maths: `w = w - alpha * dj_dw`.
- No classes, type hints, decorators, argparse, logging, list comprehensions or clever one-liners.
- Short plain-English comments above each block. Explain every new symbol the first time it appears.
- Start with the simplest version: one feature before several.
- End with `if __name__ == "__main__":` and `main()`.
- Run it and check the printout is sensible. If it looks wrong, fix the code, not the comment.

### The lesson README

In this order:

1. `# NN · Title`, then **one sentence** with an everyday example (guessing house prices from size).
2. The GIF, with alt text that says what happens in it.
3. `## Run it`: the command and its exact printout.
4. `## The maths, one piece at a time`: for each formula, first say in words what it means, then show the formula, then point to the exact line, like this: `` [line 36](linear_regression.py#L36), `cost += (f_wb - y[i]) ** 2` ``. The quoted code must be on the same line of the README as the link; the tests check that it really is on that line of the code.
5. `## Try it yourself`: a table of changes to `main()`, what you will see, and why. Every printout must come from running the code.
6. `## Words to know`: a short glossary.
7. `## Next`: the next lesson, and a link to the advanced version.

Cut any maths a beginner does not need for the idea. Short sentences. UK spelling. No em dashes. Never "simply", "obviously" or "trivially". No hype words.

### The test file

- Compare the lesson's answer with scikit-learn or PyTorch on the same data.
- Include the README check:

```python
def test_readme(check_lesson_readme):
    assert check_lesson_readme(__file__, "linear_regression.py") >= 10
```

### The animation

- Use the shared `plotstyle.py` (`ps.apply()`, `ps.save_gif(...)`), so every GIF looks like part of one set.
- At most 8 seconds and under 3 MB. Light background, large text, plain numbers on axes (1, 10, 100, not 10²).
- Use the lesson's own functions, so the picture shows the code the reader is studying.
- Look at a few frames before submitting, for overlapping labels and anything cut off.

## Advanced versions

Each folder in `advanced/` has `model.py`, `test_model.py`, `animate.py`, `demo.gif` and a README with these sections, in order: Run it, Intuition, The maths, Code walkthrough, Where it breaks, Common mistakes, Further reading.

`model.py` follows the same style as the lessons (`main()` first, the same names, plain functions, no classes), with two differences:
- it does the maths on whole arrays at once (`x @ w`, `x.T @ error`) instead of loops;
- its comments act as a bridge from the lessons. Where a line replaces a loop, the comment shows the loop it replaces. Each new NumPy or maths tool (`@`, `.T`, `np.linalg.solve`, eigenvalues) is explained in plain words where it first appears.

It must use NumPy only and be at most 200 lines.

- Tests compare against scikit-learn or PyTorch and list every tolerance in the module docstring. Never loosen a tolerance to make a test pass: find out why it fails, and if the reference library differs for a documented reason, test that difference openly.
- Every "where it breaks" example is runnable and ends in assertions, because CI runs every code block in every advanced README.
- Further reading lists only real, well-known sources. If you are not certain a source exists exactly as cited, leave it out.

## Before opening a pull request

```bash
make all
```

This runs ruff, every test (including the README checks and the repository standards checks) and regenerates every GIF. Generation is deterministic, so if a GIF changes that you did not mean to change, find out why.
