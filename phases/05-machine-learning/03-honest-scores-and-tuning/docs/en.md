# Honest Scores and Tuning

> Score a model on rows it never touched, and tune its settings without peeking at the final exam.

**Type:** Build   **Prerequisites:** Fit a Line, Draw a Boundary   **Time:** ~20 minutes

![Cover illustration for Honest Scores and Tuning](../assets/cover.jpg)

*AI-generated illustration (Z-Image Turbo)*

## In Plain Words

A student who sees the exam questions in advance can score full marks without learning anything. A model is the same: its score on rows it trained on tells you little.

So keep some rows locked away. Tune on the rest, and open the locked rows once at the end for the score you report.

## Key Terms

- **Overfitting**: fitting the training rows so tightly that new rows do worse.
- **Validation set**: rows used to compare settings, never to fit.
- **Cross-validation**: rotating which slice is held out, then averaging the scores.
- **Hyperparameter**: a setting you choose before fitting, such as polynomial degree.
- **Test set**: rows sealed until one final score.

## The Problem

You have 60 noisy points. A polynomial of higher degree always matches the training points better. Which degree should you trust, and what score can you honestly report?

## The Concept

Split first: 30 development rows and 30 sealed test rows. Inside the development rows, 5-fold cross-validation scores each degree on slices the fit did not see.

```text
30 development rows in 5 folds
held out each time: 30 / 5 = 6 rows
used to fit:        30 - 6 = 24 rows

degree 4, mean squared error on each fold:
0.149  0.224  0.213  0.081  0.088
they add up to 0.755
cross-validated error: 0.755 / 5 = 0.151

degree 1: 0.232
degree 4: 0.151  <- lowest, so pick this
degree 9: 120.314
```

[![Higher degrees hug the points while validation error turns upward](../assets/clip.gif)](../assets/clip.mp4)

*From degree 1 to 9 the training error (blue) flattens near 0.08 while validation error (orange) bottoms out at degree 4 and then climbs to 120.*

![Development rows and sealed test rows](../assets/diagram-split-plan.gif)

*Fit and tune on the blue rows. The red test rows are opened once.*

![Try a degree, score it on held-out folds, keep the best](../assets/diagram-tuning-loop.gif)

*Every degree gets the same five folds. The lowest average error wins (green).*

![Training and validation error by degree, and the peeking effect](../assets/fig-validation-and-peeking.gif)

*Left: training error blue, cross-validated error orange. Right: the best of 300 random guessers scores 0.80 on the rows used to pick it (orange), but only 0.50 on fresh rows (blue).*

<details><summary>The math (optional)</summary>

For 5 folds, each row is held out exactly once. The cross-validated error is the mean of the 5 held-out mean squared errors.

Among 300 coin-flip guessers on 20 labels, the best one scores well above 0.5 by luck alone. Choosing a winner on a set and reporting on that same set inflates the score.

</details>

## Build It

Cross-validation is a loop over held-out slices.

```python
# 30 rows, k = 5, degree d = 4
for val in folds(len(x), k):                   # 6 row numbers held out
    tr = np.setdiff1d(np.arange(len(x)), val)  # the other 24
    errs.append(mse(fit(x[tr], y[tr], d), x[val], y[val]))
# errs: 0.149, 0.224, 0.213, 0.081, 0.088
```

Pick on the development rows, then score the sealed rows once.

```python
d = pick(xd, yd)  # 4
print(mse(fit(xd, yd, d), xt, yt))  # 0.062 on the sealed rows
```

```bash
cd ai-engineering-in-motion
python3 -m pytest phases/05-machine-learning/03-honest-scores-and-tuning -q
python3 phases/05-machine-learning/03-honest-scores-and-tuning/code/main.py
```

## Use It

In practice, call `cross_val_score` and `GridSearchCV` from scikit-learn. Check that its best degree matches `pick()` on the same rows.

Sources: [scikit-learn cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html).

## Ship It

`outputs/skill-honest-evaluation.md` audits an evaluation for leaks and peeking.

## Exercises

1. With 30 rows and 3 folds, how many rows are held out, and how many fit? And with 10 folds?
2. Setting A has fold errors 0.2, 0.1 and 0.3. Setting B has 0.1, 0.1 and 0.7. Which one do you pick?
3. In `code/main.py`, change `n_models: int = 300` to `n_models: int = 3000`. How do the two scores in the last output line change?

<details><summary>Answers</summary>

1. 3 folds hold out 10 rows and fit on 20. 10 folds hold out 3 and fit on 27.
2. A. Its average is 0.6 / 3 = 0.2, and B's is 0.9 / 3 = 0.3.
3. The score on the chosen rows rises from 0.80 to 0.85, and fresh rows stay near 0.50. More guessers means more luck to pick from, not more skill.

Site mission: `k=5` is larger here, 0.151 against 0.124 for `k=3`.

</details>
