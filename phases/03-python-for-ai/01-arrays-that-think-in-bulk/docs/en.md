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

You have six emails described by two numbers, their length and their link count. You want the email most similar to email 0, the first row below. Length is in hundreds and links in single digits, so which number decides?

```python
# six emails: [length in words, number of links]
X = np.array([[120, 1], [125, 9], [190, 1], [300, 4], [360, 6], [450, 7]], dtype=float)
```

## The Concept

Similar means a small distance: square each gap, add, take the square root.

```text
spread: 122.7 words, 2.98 links
email 0 to email 1: 5 words and 8 links apart
  raw           sqrt(25 + 64)  = 9.4    nearest
  standardized  5/122.7 = 0.04, 8/2.98 = 2.68  -> 2.68
email 0 to email 2: 70 words and 0 links apart
  raw           sqrt(4900 + 0) = 70
  standardized  70/122.7 = 0.57, 0/2.98 = 0    -> 0.57  nearest
```

[![Six points moving from raw units to standardized units](../assets/clip.gif)](../assets/clip.mp4)

*After each column is rescaled, the nearest neighbour of email 0 changes from email 1 to email 2.*

![One row of means used on every row](../assets/diagram-stretch-mean.gif)

*The mean row is stretched down every row, not copied.*

![The broadcasting rule](../assets/diagram-broadcast-rule.gif)

*Sizes must be equal or 1, checked from the right.*

![Distances before and after standardizing](../assets/fig-nearest-before-after.gif)

*Raw distances follow length. Standardized distances count both columns.*

<details><summary>The math (optional)</summary>

The mean length is 1545 / 6 = 257.5 and the mean link count is 28 / 6 = 4.67. The spread (standard deviation) is 122.7 for length and 2.98 for links.

Raw, email 0 to email 1 is √(5² + 8²) = 9.43 and to email 2 is 70, so length wins. Standardized, they are 2.68 and 0.57, because the 8-link gap is now 2.7 spreads.

</details>

## Build It

`broadcast_shape` compares shapes from the last number backwards. Each pair must be equal, or one must be 1. A size missing on the left counts as 1. So `(6, 2)` fits `(2,)`, one row of two numbers, but not `(6,)`.

`np` means NumPy (`pip install numpy`), and `axis=0` gives one mean per column.

```python
def standardize(X):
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

NumPy checks shapes with `np.broadcast_shapes`. Averaging along `axis=1` gives shape (6,), which does not fit (6, 2). For column means, use `axis=0`. For row means, add `keepdims=True` to keep shape (6, 1).

Sources: [NumPy broadcasting](https://numpy.org/doc/stable/user/basics.broadcasting.html),
[numpy.broadcast_shapes](https://numpy.org/doc/stable/reference/generated/numpy.broadcast_shapes.html).

## Ship It

`outputs/skill-shape-check.md` finds shape and axis mistakes before they give wrong numbers.

## Exercises

1. Predict the shape of `np.ones((5, 1, 3)) + np.ones((4, 1))`, then check it.
2. In `standardize`, change both `axis=0` to `axis=1, keepdims=True`, add `print(standardize(X))` at the end of `code/main.py`, and run it. What is wrong?
3. Add a third column to `X` and see whether email 0's nearest neighbour changes.
