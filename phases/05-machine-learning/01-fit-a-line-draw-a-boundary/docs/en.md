# Fit a Line, Draw a Boundary

> Supervised learning in two flavors: predict a number with a line, or pick a category with a boundary.

**Type:** Build   **Prerequisites:** Vectors and Matrices, Gradients and Descent   **Time:** ~20 minutes

![Cover illustration for Fit a Line, Draw a Boundary](../assets/cover.jpg)

*AI-generated illustration (Z-Image Turbo)*

## In Plain Words

A teacher shows past exam scores next to hours studied. You spot the pattern, then guess a new student's score. That is supervised learning: examples that come with right answers.

For a number, draw a line through the points. For a category, draw a boundary between groups. Either way, start with a guess and nudge it until the mistakes shrink.

## Key Terms

- **Regression**: predicting a number, such as a score.
- **Classification**: predicting a category, such as pass or fail.
- **Gradient descent**: nudging the rule a little downhill on the error, again and again.
- **Baseline**: a dumb guess a real model must beat, such as always saying the average.
- **Recall**: of all true class 1 rows, the share the model finds.

## The Problem

You have 30 students with scaled study time and a score, and 80 points that belong to two groups. Can a rule beat the dumb baseline on both?

## The Concept

Both models are a weighted sum of the inputs. Regression reads the sum as the answer. Classification squeezes it through a sigmoid into a probability and cuts at a threshold.

One step by hand:

```text
two students: (x 0, y 1) and (x 1, y 3)
rule: guess = w x + b, start at w 0, b 0
learning rate (lr) 0.5

guesses 0 and 0, misses -1 and -3
error: (1 + 9) / 2 = 5

slope for w: 2 x (-1 x 0 + -3 x 1) / 2 = -3
slope for b: 2 x (-1 + -3) / 2 = -4
w = 0 - 0.5 x -3 = 1.5
b = 0 - 0.5 x -4 = 2

guesses 2 and 3.5, misses 1 and 0.5
error: (1 + 0.25) / 2 = 0.625
```

[![A line and a boundary settle as gradient descent runs](../assets/clip.gif)](../assets/clip.mp4)

*Top: the blue line settles from error 1.79 to 0.14 (orange: always the mean). Bottom: the boundary between class 0 (orange) and class 1 (blue) reaches accuracy 0.96 (guessing: 0.50).*

![Regression gives a number and classification gives a category](../assets/diagram-two-answers.gif)

*One learned rule (purple) can answer with a number or a category.*

![Guess, measure, nudge, repeat](../assets/diagram-fit-by-steps.gif)

*Each pass measures the error, nudges the rule, and checks the baseline (red).*

![The fitted line and the effect of the threshold](../assets/fig-line-and-threshold.gif)

*Left: the line (blue) has 12 times less error than the mean (orange). Right: a lower threshold raises recall (blue) but can lower accuracy (orange).*

<details><summary>The math (optional)</summary>

The line is y = wx + b. Its error is the mean of (wx + b - y)^2, and each step moves w and b against that error's slope.

The classifier turns a score z into a probability p = 1 / (1 + e^-z). A point on the boundary has z = 0, so p = 0.5.

</details>

## Build It

Gradient descent on the squared error. `fit_line_exact()` checks it.

```python
# x = [0, 1], y = [1, 3], w = b = 0, lr = 0.5
r = w * x + b - y  # misses: [-1, -3]
w, b = w - lr * 2 * np.mean(r * x), b - lr * 2 * np.mean(r)  # 1.5, 2.0
```

The logistic version uses the same loop with a sigmoid.

```python
# X: 80 rows of 2 numbers, y: 0 or 1 for each row
p = sigmoid(X @ w + b)  # 80 probabilities, all 0.5 while w and b are 0
w, b = w - lr * X.T @ (p - y) / len(y), b - lr * np.mean(p - y)
```

```bash
cd ai-engineering-in-motion
python3 -m pytest phases/05-machine-learning/01-fit-a-line-draw-a-boundary -q
python3 phases/05-machine-learning/01-fit-a-line-draw-a-boundary/code/main.py
```

## Use It

In practice, call scikit-learn: `LinearRegression().fit(X, y)` or `LogisticRegression().fit(X, y)`. Compare coefficients with `fit_line_exact()`.

Sources: [scikit-learn linear models](https://scikit-learn.org/stable/modules/linear_model.html).

## Ship It

`outputs/skill-baseline-first.md` makes a model prove it beats a dumb baseline.

## Exercises

1. Redo the hand step with learning rate 5. What is the new error?
2. In `code/main.py`, change `(0.7, 0.5, 0.3)` to `(0.3, 0.2, 0.1)`. Which is the highest threshold with recall 1.0?
3. Of 20 rows, 8 are class 1. A model finds 6 of them and gets 11 of the other 12 right. Find recall, accuracy and baseline.

<details><summary>Answers</summary>

1. w = 15 and b = 20, so the guesses are 20 and 35 and the misses 19 and 32. The error is (361 + 1024) / 2 = 692.5, up from 5: the step jumped far past the bottom.
2. 0.2. The output is 0.97, 1.0 and 1.0. The label still says 0.7/0.5/0.3.
3. Recall 6 / 8 = 0.75, accuracy 17 / 20 = 0.85, baseline 12 / 20 = 0.60.

Site mission: no. Accuracy falls to 0.75, because the clouds now overlap. Guessing still gets 0.50.

</details>
