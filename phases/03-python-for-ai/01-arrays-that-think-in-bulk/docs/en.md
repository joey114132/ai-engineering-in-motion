# Arrays That Think in Bulk

> Do one operation on a whole table of numbers at once, and learn the shape rule that makes it work.

**Type:** Build   **Prerequisites:** Vectors and Matrices   **Time:** ~15 minutes

![Cover illustration for Arrays That Think in Bulk](../assets/cover.jpg)

*AI-generated illustration (Z-Image Turbo)*

## In Plain Words

Think of a teacher adjusting a whole class's marks. She does not recompute each mark by hand. She says "subtract the class average from everyone", and the single instruction is applied to every row.

Arrays work this way. One instruction covers every row, far faster than a hand-written loop.

## Key Terms

- **Shape**: how many rows, columns and so on a grid of numbers has, written as a tuple such as (6, 2).
- **Array**: a block of numbers of one type with a fixed shape.
- **Broadcasting**: stretching a smaller array across a bigger one so they can be combined.
- **Standardize**: rescale each column to average zero and spread one. Spread means how far values usually sit from the average.
- **Axis**: the direction an operation runs along. Axis 0 goes down the rows, giving one result per column.
- **NumPy**: the Python library this lesson uses for arrays. Code calls it np.

## The Problem

You have six emails described by two numbers, their length and their link count. You want the email most similar to email 0, the first row below. Length is in hundreds, links in single digits: which decides?

```python
# six emails: [length in words, number of links]
X = np.array([[120, 1], [125, 9], [190, 1], [300, 4], [360, 6], [450, 7]], dtype=float)
```

## The Concept

Similar means a small distance: square each gap, add, take the square root. To standardize, first divide each gap by its column's spread.

```text
spread: 122.7 words, 2.98 links

email 0 to 1: 5 words, 8 links apart
  raw: sqrt(25 + 64) = 9.4  (nearest)
  standardized:
    5 / 122.7 = 0.04, 8 / 2.98 = 2.68
    sqrt(0.0016 + 7.18) = 2.68

email 0 to 2: 70 words, 0 links apart
  raw: sqrt(4900 + 0) = 70
  standardized:
    70 / 122.7 = 0.57, 0 / 2.98 = 0
    sqrt(0.32 + 0) = 0.57  (nearest)
```

[![Six points moving from raw units to standardized units](../assets/clip.gif)](../assets/clip.mp4)

*Rescaling moves the nearest neighbour (green line) of email 0 (orange) from email 1 to 2.*

![One row of means used on every row](../assets/diagram-stretch-mean.gif)

*The means (yellow) are stretched down every row (purple), not copied.*

![The broadcasting rule](../assets/diagram-broadcast-rule.gif)

*From the right, sizes must be equal or 1 (green), else an error (red).*

![Distances before and after standardizing](../assets/fig-nearest-before-after.gif)

*Orange is nearest. Raw distances follow length; standardized ones count both columns.*

<details><summary>The math (optional)</summary>

The mean length is 1545 / 6 = 257.5 and the mean link count is 28 / 6 = 4.67. The spread (standard deviation) is 122.7 for length and 2.98 for links.

Raw, email 0 to email 1 is √(5² + 8²) = 9.43 and to email 2 is 70, so length wins. Standardized, they are 2.68 and 0.57, because the 8-link gap is now 2.7 spreads.

</details>

## Build It

`broadcast_shape` compares shapes from the last number backwards. Each pair must be equal, or one must be 1. A size missing on the left counts as 1. So `(6, 2)` fits `(2,)`, one row, but not `(6,)`.

`np` means NumPy (`pip install numpy`), and `axis=0` gives one mean per column.

```python
def standardize(X):  # email 0, [120, 1] -> [-1.12, -1.23]
    # axis=0 goes down the rows: one mean and one spread (std) per column
    return (X - X.mean(axis=0)) / X.std(axis=0)
```

`pairwise` finds all 6 × 6 distances at once.

```bash
cd ai-engineering-roadmap-guide
python3 -m pytest phases/03-python-for-ai/01-arrays-that-think-in-bulk -q
python3 phases/03-python-for-ai/01-arrays-that-think-in-bulk/code/main.py
```

## Use It

`np.broadcast_shapes` checks shapes. Averaging along `axis=1` gives (6,), which does not fit (6, 2); add `keepdims=True` to keep (6, 1).

Sources: [NumPy broadcasting](https://numpy.org/doc/stable/user/basics.broadcasting.html),
[numpy.broadcast_shapes](https://numpy.org/doc/stable/reference/generated/numpy.broadcast_shapes.html).

## Ship It

`outputs/skill-shape-check.md` finds shape and axis mistakes before they give wrong numbers.

## Exercises

1. By hand, what shape do (5, 1, 3) and (4, 1) give together?
2. By hand, email 3 is 180 words and 3 links from email 0. How far is that, standardized?
3. In `standardize` in `code/main.py`, change both `axis=0` to `axis=1, keepdims=True`, add `print(standardize(X))` at the end and run it. What is wrong?

<details><summary>Answers</summary>

1. (5, 4, 3). From the right: 3 and 1 give 3, 1 and 4 give 4, 5 and a missing size give 5.
2. 180 / 122.7 = 1.47 and 3 / 2.98 = 1.01. sqrt(2.16 + 1.02) = 1.78.
3. Every row prints 1 and -1. Each email was rescaled by itself, so the differences between emails are gone.

Site mission: yes, to email 3. Its distance is 1.81, against 2.68 for email 1 and 2.93 for email 2.

</details>
