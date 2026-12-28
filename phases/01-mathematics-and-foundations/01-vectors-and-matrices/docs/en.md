# Vectors and Matrices

> See what a matrix does to every point, and find the directions it never turns.

**Type:** Build   **Prerequisites:** high-school algebra, a little Python   **Time:** ~15 minutes

![Cover illustration for Vectors and Matrices](../assets/cover.jpg)

*AI-generated illustration (Z-Image Turbo)*

## In Plain Words

A matrix is a rule that moves every point of a sheet at once. Pin a rubber sheet at its centre and pull two opposite corners outward.

Most arrows from the pin tilt toward the pull. Arrows along the pull only get longer, and arrows straight across it stay put. Arrows that keep their line are eigenvectors.

## Key Terms

- **Vector**: a list of numbers, such as (1, 0), which can be drawn as an arrow from (0, 0). AI models use long ones.
- **Matrix**: a grid of numbers that turns one vector into another. Its lines across are rows and its lines down are columns.
- **Eigenvector**: an arrow the matrix does not tilt. Its length may change, but it stays on the same line.
- **Eigenvalue**: how many times longer an eigenvector becomes. Two means double, one means no change, and a negative number flips it.
- **Determinant**: how many times larger areas become. Two means doubled, and zero means the sheet is squashed flat.

## The Problem

A neural network turns numbers into new numbers in steps called layers. Here a layer is a matrix. What does it do, without trying every input?

## The Concept

What a matrix does to arrows, a layer does to data.

[![A grid pulled along one diagonal by a matrix](../assets/clip.gif)](../assets/clip.mp4)

*Green lies along the pull and only grows. Blue tilts.*

Each row gives one number: multiply matching numbers, then add.

```text
matrix A        vector
1.5  0.5        (1, 0)
0.5  1.5

row 1: 1.5 x 1 + 0.5 x 0 = 1.5
row 2: 0.5 x 1 + 1.5 x 0 = 0.5
output: (1.5, 0.5)
```

![A layer applies one matrix to an input vector](../assets/diagram-layer-flow.gif)

*That sum: input (blue), rule (purple), output (green).*

Now try the diagonals, then repeat `A` on (1, 0).

```text
(1, 1)  -> (2, 2)   2 times longer
(1, -1) -> (1, -1)  no change

(1, 0) -> (1.5, 0.5) -> (2.5, 1.5)
       -> (4.5, 3.5)
```

The diagonals are eigenvectors, eigenvalues 2 and 1. The repeated arrow leans toward (1, 1).

![Arrows along two directions keep their line](../assets/diagram-eigen-cases.gif)

*Green and yellow keep their line. Red tilts.*

![Turn and stretch against input direction](../assets/fig-turn-and-stretch.gif)

*At 45 and 135 degrees: no turn (blue), extreme stretch (orange).*

<details><summary>The math (optional)</summary>

An eigenvector `v` and its eigenvalue `λ` (lambda) satisfy `Av = λv`.

For a matrix with rows (a, b) and (c, d), the eigenvalues solve `λ² - (a+d)λ + (ad - bc) = 0`. For `A` this is `λ² - 3λ + 2 = 0`, so `λ` is 2 or 1.

The determinant is `ad - bc`. For `A` it is 1.5 x 1.5 - 0.5 x 0.5 = 2, so a square with sides of 1 grows to area 2.

</details>

## Build It

Code writes `A` as `[[1.5, 0.5], [0.5, 1.5]]`, one inner bracket per row. `B` first, then `A`, is `A(Bx)`, or `matmul(A, B)`: the matrix next to `x` acts first.

```python
def matvec(A, x):  # A, [1, 0] -> [1.5, 0.5]
    if any(len(row) != len(x) for row in A):  # the sizes must fit
        raise ValueError(f"shape mismatch: a matrix with {len(A[0])} columns cannot act on a vector of length {len(x)}")
    return [dot(row, x) for row in A]  # dot: multiply matching numbers, then add

def matmul(A, B):  # A, [[2, 0], [0, 1]] -> [[3, 0.5], [1, 1.5]]
    cols = [matvec(A, [row[j] for row in B]) for j in range(len(B[0]))]
    return [[col[i] for col in cols] for i in range(len(A))]
```

A matrix with 3 rows and 2 columns takes 2 numbers, one per column, and gives 3, one per row. `eig2()` finds each eigenvalue and a unit eigenvector, or fails for a 90-degree turn.

```python
# eig2(A) -> 2 with [0.707, 0.707], and 1 with [0.707, -0.707]
(a, b), (c, d) = A  # the two rows of A
lam = (a + d) / 2 + s * math.sqrt((a + d) ** 2 / 4 - (a * d - b * c))  # s is +1 or -1
v = [b, lam - a]  # solves (A - lam I) v = 0 when b is not zero
```

```bash
cd ai-engineering-roadmap-guide
python3 -m pytest phases/01-mathematics-and-foundations/01-vectors-and-matrices -q
python3 phases/01-mathematics-and-foundations/01-vectors-and-matrices/code/main.py
```

## Use It

NumPy: `A @ x` and `np.linalg.eig(A)`. It may reorder eigenvalues or flip a sign.

Sources: [numpy.linalg.eig](https://numpy.org/doc/stable/reference/generated/numpy.linalg.eig.html),
[Mathematics for Machine Learning](https://mml-book.github.io/).

## Ship It

`outputs/skill-matrix-shape-check.md` checks a product's shapes and order, and finds the directions a matrix only stretches.

## Exercises

1. By hand, send (1, 0), (0, 1), (1, 1) through `[[2, 0], [0, 1]]`. Which tilts?
2. `B = [[0, -1], [1, 0]]`. Send (1, 0) through `B`, then the lesson's `A`. Does the other order land there too?
3. Send (1, 1) through `B`. Why has `B` no eigenvector?

<details><summary>Answers</summary>

1. (2, 0), (0, 1) and (2, 1). Only (1, 1) tilts, so the other two are eigenvectors.
2. No. `B` then `A` gives (0.5, 1.5). `A` then `B` gives (-0.5, 1.5). Order matters.
3. It lands on (-1, 1). `B` turns every arrow by 90 degrees, so none keeps its line.

Site mission: (1, 0) and (0, 1), with eigenvalues 1 and 2. (1, 1) goes to (1, 2), so it tilts.

</details>
