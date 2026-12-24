# Vectors and Matrices

> See what a matrix does to every point, and find the directions it never turns.

**Type:** Build   **Prerequisites:** high-school algebra, a little Python   **Time:** ~15 minutes

![Cover illustration for Vectors and Matrices](../assets/cover.jpg)

*AI-generated illustration (Z-Image Turbo)*

## In Plain Words

A matrix is a rule that moves every point of a sheet at once. Pin a rubber sheet at its centre and pull two opposite corners outward. An arrow from the pin to any point follows that point.

Most arrows get longer and tilt toward the pull. An arrow lying exactly along the pull only gets longer, so it stays on its line. That arrow is an eigenvector.

## Key Terms

- **Vector**: a list of numbers, such as a point's position or the numbers an AI model uses for a word.
- **Matrix**: a grid of numbers that turns every input vector into an output vector by one fixed rule.
- **Eigenvector**: a direction the matrix only stretches. The arrow comes out on the same line, never turned.
- **Eigenvalue**: how many times longer its eigenvector comes out. A negative one also flips it.
- **Determinant**: the factor by which a matrix scales areas. Zero means the sheet is flattened.

## The Problem

A neural network turns numbers into new numbers in steps called layers. Here a layer is a matrix. What does it do, without trying every input?

## The Concept

What a matrix does to arrows, a layer does to data.

[![A grid pulled along one diagonal by a matrix](../assets/clip.gif)](../assets/clip.mp4)

*A pinned grid is pulled along one diagonal. Green only grows, and blue tilts.*

![A layer applies one matrix to an input vector](../assets/diagram-layer-flow.gif)

*One matrix acts on every vector that enters.*

![Arrows along two directions keep their line](../assets/diagram-eigen-cases.gif)

*Only two directions keep their line.*

![Turn and stretch against input direction](../assets/fig-turn-and-stretch.gif)

*The turn is zero at exactly two directions, where stretch is largest or smallest.*

<details><summary>The math (optional)</summary>

A matrix times a vector is `Ax`. Applying `B` first and `A` second is the single matrix `AB`, and `AB` differs from `BA`. An eigenvector satisfies `Av = λv`.

For a 2 by 2 matrix with entries a, b, c, d, the eigenvalues solve `λ² - (a+d)λ + (ad - bc) = 0`. Here `A = [[1.5, 0.5], [0.5, 1.5]]` (one inner bracket per row), so `λ² - 3λ + 2 = 0` gives `λ = 2` and `λ = 1`, with eigenvectors along (1, 1) and (1, -1).

The arrow (1, 0) is on neither line. It lands on (1.5, 0.5), turned 18.4 degrees. The determinant is 2 times 1, which is 2, so the unit square grows to area 2. Repeating `A` makes arrows off both lines lean toward (1, 1).

</details>

## Build It

Each output number is one row *dotted* with the vector: multiply matching numbers, then add.

```python
A = [[1.5, 0.5], [0.5, 1.5]]  # each inner bracket is one row
[1.5 * 1 + 0.5 * 0, 0.5 * 1 + 1.5 * 0]  # A times [1, 0] gives [1.5, 0.5]
# A again gives [2.5, 1.5], and again [4.5, 3.5]
```

Apply `A` again and again, and (1, 0) leans ever closer to (1, 1). Doing `B` first, then `A`, is `matmul(A, B)`, because the matrix next to the vector acts first: `A(Bx)`.

```python
def matvec(A, x):
    return [dot(row, x) for row in A]

def matmul(A, B):
    cols = [matvec(A, [row[j] for row in B]) for j in range(len(B[0]))]
    return [[col[i] for col in cols] for i in range(len(A))]
```

A 3 by 2 matrix turns a length 2 vector into length 3; other lengths raise a shape error. `eig2()` finds each eigenvalue and a unit eigenvector. A 90-degree turn has none, so it fails.

```python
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

NumPy does this at any size: `A @ x` and `np.linalg.eig(A)`. Unlike `eig2`, it does not sort eigenvalues and may flip a sign.

Sources: [numpy.linalg.eig](https://numpy.org/doc/stable/reference/generated/numpy.linalg.eig.html),
[Mathematics for Machine Learning](https://mml-book.github.io/).

## Ship It

`outputs/skill-matrix-shape-check.md` checks a product's shapes and order, and finds the directions a matrix only stretches.

## Exercises

1. Use `[[2, 0], [0, 1]]` and predict its eigenvectors before running `eig2`.
2. Compare `matmul(A, B)` with `matmul(B, A)` for `B = [[2, 0], [0, 1]]`.
3. Try `[[0, -1], [1, 0]]` and say why `eig2` raises an error.
