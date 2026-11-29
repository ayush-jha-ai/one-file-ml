# Good first issues

Drafts ready to be opened as GitHub issues with the `good first issue` label. Each one is scoped so a first-time contributor can finish it in a few evenings, and each says exactly what "done" means. Read [CONTRIBUTING.md](CONTRIBUTING.md) first.

---

## 1. New beginner lesson: logistic regression with two features

**Labels:** `good first issue`, `beginner lesson`

Linear regression goes from one feature (lesson 01) to several (lesson 02). Logistic regression (lesson 04) only has the one-feature version, so the step to several features is missing.

**Tasks**
- [ ] Add `beginner/04b-logistic-regression-two-features/`, or renumber the lessons after 04 if maintainers prefer.
- [ ] Code in the lesson style: tumours with two features (size and roughness), a `predict` with a loop over features as in lesson 02, and the `sigmoid` from lesson 04.
- [ ] A test comparing $w$ and $b$ with `sklearn.linear_model.LogisticRegression(penalty=None)`.
- [ ] An animation of the decision boundary, which is now a straight line across a 2D picture, moving into place.
- [ ] A README in the lesson structure. Explain why the boundary $w_1 x_1 + w_2 x_2 + b = 0$ is a straight line.

**Done when** `make all` passes and the README's "Try it yourself" printouts match the code.

---

## 2. New beginner lesson: naive Bayes

**Labels:** `good first issue`, `beginner lesson`

Naive Bayes guesses a label by asking "how typical is this example of each class?", a different idea from every lesson so far.

**Tasks**
- [ ] `beginner/14-naive-bayes/naive_bayes.py` in the lesson style: per-class averages and spreads computed with loops, then a score for each class.
- [ ] A test against `sklearn.naive_bayes.GaussianNB` (`theta_`, `var_`, `predict`). scikit-learn adds a tiny `var_smoothing` amount to every variance; match it explicitly.
- [ ] An animation and a README in the lesson structure. One "Try it yourself" row should show what goes wrong when two features are copies of each other.
- [ ] Add the lesson to the learning path in the top-level README.

**Done when** `make all` passes.

---

## 3. Translate a beginner lesson

**Labels:** `good first issue`, `translation`

Many learners find technical ideas easier in their first language.

**Tasks**
- [ ] Pick a lesson (01 is a good start) and a language you write fluently.
- [ ] Create `translations/<language-code>/01-linear-regression.md`, for example `translations/es/01-linear-regression.md`.
- [ ] Translate the prose. Keep code, formulas and line links unchanged, adjusting relative paths to `../../beginner/01-linear-regression/linear_regression.py#L36`.
- [ ] Note at the top which commit of the English README you translated, so later changes can be tracked.

**Done when** a second fluent speaker has reviewed it and every link works on GitHub.

---

## 4. Check the animations for colour-vision accessibility

**Labels:** `good first issue`, `accessibility`

The animations use at most three colours (blue, orange, aqua), chosen to stay distinguishable for common colour-vision differences. That has not been checked frame by frame.

**Tasks**
- [ ] Write a small script in `tools/` that loads each `demo.gif` (beginner and advanced), simulates deuteranopia, protanopia and tritanopia on a few frames, and saves a contact sheet.
- [ ] List any frame where two groups or two lines become hard to tell apart.
- [ ] For each problem, propose a fix in that `animate.py`: labels on the lines, different marker shapes or line styles. Colour should never be the only clue.

**Done when** the review is posted on the issue and any fixes are merged with regenerated GIFs.

---

## 5. Add early stopping to advanced gradient boosting

**Labels:** `good first issue`, `advanced`

The first "where it breaks" example in [`advanced/10-gradient-boosting/`](advanced/10-gradient-boosting/) shows accuracy on new data peaking and then falling as rounds are added. Its fix, stopping early on a held-out set, is described but not implemented.

**Tasks**
- [ ] Add optional `validation_fraction` and `n_iter_no_change` parameters to `gradient_boosting` in `advanced/10-gradient-boosting/model.py`, staying under 200 lines.
- [ ] Test against `GradientBoostingClassifier(validation_fraction=..., n_iter_no_change=...)`. Its split is random, so test the stopping rule on a fixed held-out set.
- [ ] Add a runnable example to that README showing how much of the lost accuracy early stopping recovers.

**Done when** the stopping round matches scikit-learn on a fixed split and `make all` passes.
