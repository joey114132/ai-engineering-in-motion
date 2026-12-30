# Preprocessing and Features

> Turn a cleaned table into numbers a model can use, without peeking at the test rows.

**Type:** Build   **Prerequisites:** Collect and Clean   **Time:** ~15 minutes

![Cover illustration for Preprocessing and Features](../assets/cover.jpg)

*AI-generated illustration (Z-Image Turbo)*

## In Plain Words

Preprocessing fills gaps and puts columns on one scale. Each step learns a number from the data, such as the middle value that fills a gap.

Learn those numbers from the practice rows only. If the exam rows join in, the average moves toward them. The exam then looks too much like practice, and your score looks better than it will be in real use.

## Key Terms

- **Imputation**: filling a gap with a learned value, such as the median of the training rows.
- **Standardisation**: shifting a column to mean zero and spread one, so columns share one scale.
- **One-hot encoding**: turning a category into one yes-or-no column per category.
- **Feature engineering**: building a new column from old ones, such as a flag for age 45 or older.
- **Data leakage**: test-row information sneaking into training, which makes scores look better than they are.

## The Problem

Your table has twelve people, two missing ages, and cities as words. A model needs numbers. If you scale before splitting, test ages quietly shape the scaling. How do you avoid that leak?

## The Concept

Split first, learn the numbers on the train rows, then apply them to every row.

```text
9 train rows: median 45, mean 45, spread 6.73
3 test ages: 36, 29, 31

honest: subtract train mean, divide by spread
(36 - 45) / 6.73 = -1.34
(29 - 45) / 6.73 = -2.38
(31 - 45) / 6.73 = -2.08
mean: (-1.34 - 2.38 - 2.08) / 3 = -1.93

leaky, all 12 rows: mean 40.83, spread 8.13
mean test age: (36 + 29 + 31) / 3 = 32
(32 - 40.83) / 8.13 = -1.09
```

[![Dots slide from raw ages to scaled ages](../assets/clip.gif)](../assets/clip.mp4)

*Gaps fill with the train median, then train (blue) and test (orange) dots scale with train numbers. Green marks the train mean.*

![Learn on train, reuse on test](../assets/diagram-fit-on-train.gif)

*Test rows (yellow) only receive numbers learned from train rows (blue).*

![Raw columns become features](../assets/diagram-columns-to-features.gif)

*Raw columns (grey) become model-ready columns (green).*

![Test rows against train rows, and the honest and leaky test mean](../assets/fig-leak-gap.gif)

*Left: train blue, test orange. Right: fitting on all rows (orange) lifts the test mean from -1.93 to -1.09.*

<details><summary>The math (optional)</summary>

Standardising uses `z = (x - mean) / std`. The std, called spread above, is the square root of the average squared distance from the mean. Both come from the train rows after gaps are filled with the train median.

</details>

## Build It

Learn from train rows, then apply to both sets.

```python
# fit_numeric([20, nan, 30, 40])
# -> median 30, mean 30, std 7.07
def fit_numeric(x):
    med = np.nanmedian(x)                   # 30, the gap is skipped
    filled = np.where(np.isnan(x), med, x)  # 20, 30, 30, 40
    return {"median": med, "mean": filled.mean(), "std": filled.std()}

# apply_numeric(those numbers, [40]) -> (40 - 30) / 7.07 = 1.41
def apply_numeric(p, x):
    return (np.where(np.isnan(x), p["median"], x) - p["mean"]) / p["std"]
```

`transform()` stacks the scaled age, one column per train city and the age flag. An unseen city becomes all zeros, and a missing city takes the most common train city.

```bash
cd ai-engineering-in-motion
python3 -m pytest phases/04-data-engineering/02-preprocessing-and-features -q
python3 phases/04-data-engineering/02-preprocessing-and-features/code/main.py
```

## Use It

scikit-learn's `ColumnTransformer` bundles `SimpleImputer`, `StandardScaler` and `OneHotEncoder`. Call `fit` on the train split only, then `transform` on both, and compare with `transform()`.

Sources: [scikit-learn preprocessing](https://scikit-learn.org/stable/modules/preprocessing.html),
[common pitfalls](https://scikit-learn.org/stable/common_pitfalls.html).

## Ship It

`outputs/skill-no-leak-preprocessing.md` is a checklist that catches leakage before a model is trained.

## Exercises

1. Read `AGE` in `code/main.py`, counting gaps as 45. If `FLAG_AT` drops from 45 to 40, how many flags flip?
2. Train ages are 10, a gap, 20 and 30. Fill the gap and scale a test age of 34. The spread is 7.07.
3. A test row has age 41 and an unseen city. With mean 45 and spread 6.73, which five numbers does `transform()` return?

<details><summary>Answers</summary>

1. One. Only 41 lies from 40 up to 45, so 6 flags become 7.
2. The gap gets the median 20 and the mean is 20. (34 - 20) / 7.07 = 1.98.
3. -0.59, 0, 0, 0, 0. The age is (41 - 45) / 6.73, no city column matches, and 41 is below 45.

Site mission: yes, they still differ. The honest mean is 3.53 and the leaky one 1.41. The test ages are now 58, 47 and 52, so they sit above the train mean.

</details>
