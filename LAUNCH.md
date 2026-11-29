# Launch kit

Every number below comes from running the lesson code, and each lesson's test file checks its answer in CI, so it can be quoted with confidence.

## Per lesson

| # | Hook for a social post | GIF | Most surprising thing in the lesson |
|---|---|---|---|
| 01 | Teach a computer to price houses in under 90 lines of plain Python, with every line explained. | `beginner/01-linear-regression/demo.gif` | Change one number, the step size, from 0.01 to 0.4 and the answer goes from exactly right to `nan`: "not a number". |
| 02 | Give each fact about a house its own weight, and the computer works out the price formula on its own. | `beginner/02-multiple-features/demo.gif` | It recovers the exact rule behind the data: price = 150 × size + 50 × bedrooms + 50. |
| 03 | Why measuring house size in square feet can stop a computer learning. | `beginner/03-feature-scaling/demo.gif` | With raw sizes, 100,000 steps still leave a cost of about 1,052. After scaling, the cost reaches 0 within a few hundred steps. |
| 04 | From "how much?" to "yes or no?" with one S-shaped curve. | `beginner/04-logistic-regression/demo.gif` | If the yes and no examples can be split perfectly, the model never settles: its weight keeps growing, from 7.7 to 15.8 as the steps go from 10,000 to 100,000. |
| 05 | A model that gets every training example right can still be the worse model. | `beginner/05-overfitting/demo.gif` | The curve that hits every training day exactly does 6 times worse on new days than one held back by a small penalty. A plain straight line beats both. |
| 06 | Name a fruit by asking its three closest neighbours. | `beginner/06-knn/demo.gif` | A 90 cm tall "fruit" still gets confidently called a lemon. k-nearest neighbours never says "I don't know". |
| 07 | Sort sweets into piles with no labels, in two repeated steps. | `beginner/07-kmeans/demo.gif` | It always makes exactly as many groups as you ask for. Ask for 3 and it splits the small sweets in two. |
| 08 | Squeeze two measurements into one number and keep 99.2% of the information. | `beginner/08-pca/demo.gif` | Measure height in centimetres instead of metres and the "best direction" swings from 51 degrees to 1. |
| 09 | A decision tree is 20 Questions, written in Python. | `beginner/09-decision-trees/demo.gif` | One question gets 5 of 6 animals right. The sixth, a small dog with long ears, needs a second question all to itself. |
| 10 | Ask a crowd of trees instead of one. | `beginner/10-random-forests/demo.gif` | The forest outvotes the single tree, 4 to 3, because about a third of its trees never see the one small dog that taught the single tree its rule. |
| 11 | Build a good guess from 50 tiny ones, each fixing the last one's mistakes. | `beginner/11-gradient-boosting/demo.gif` | Ask about 10 hours of practice and it predicts 77.98, the same as for 6 hours. Trees cannot continue a trend. |
| 12 | Three neurons solve a puzzle that one neuron cannot. | `beginner/12-neural-networks/demo.gif` | Start the three neurons with identical weights and they stay identical forever, every weight ending at 8.482: three copies of one neuron, and stuck. |
| 13 | The lookup trick inside language models, with snacks. | `beginner/13-attention/demo.gif` | Ask for "nothing in particular" and every snack gets exactly a quarter of the attention: the answer is the plain average. |

## Show HN

**Title**

Show HN: Learn machine learning from scratch in 13 plain-Python files

**First comment**

I rebuilt this repo so a curious beginner can learn machine learning from it: each of the 13 lessons, from linear regression to attention, is one short file with `main()` first, loops written out in full, and a README that explains each formula in words before linking to the exact line that computes it. Every lesson's answer is checked against scikit-learn or PyTorch, and every "line N" link in every README is checked automatically, so the explanations cannot drift away from the code. When you have finished, each idea has an advanced version with the full maths, faster code and a section on where the method breaks.
