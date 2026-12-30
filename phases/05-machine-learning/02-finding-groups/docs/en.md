# Finding Groups

> Unsupervised learning: find structure in data that comes with no answers.

**Type:** Build   **Prerequisites:** Fit a Line, Draw a Boundary   **Time:** ~20 minutes

![Cover illustration for Finding Groups](../assets/cover.jpg)

*AI-generated illustration (Z-Image Turbo)*

## In Plain Words

Imagine a pile of unlabeled photos. Nobody tells you the categories, but you still sort them into piles that look alike. That is unsupervised learning: no answer key, only the shape of the data.

Two jobs come up most. One is grouping similar items. The other is squeezing many measurements into a few that keep the story.

## Key Terms

- **Clustering**: sorting items into groups by similarity, with no labels.
- **k-means**: drop k centres, assign points, move centres, repeat.
- **Inertia**: the total squared distance from points to their centre.
- **PCA**: finding the directions in which the data spreads most.
- **Explained variance**: the share of the spread one direction carries.

## The Problem

You have 90 points in 2 dimensions and no labels. How many groups are there, and can the algorithm find them? Separately, you have rows of 3 numbers that look almost flat. Can 2 numbers stand in for them?

## The Concept

k-means alternates two simple moves until nothing changes. Points join the nearest centre, then each centre jumps to the middle of its points.

```text
points on a line: 1, 2, 9, 10, 11
two centres start at 1 and 2

round 1: groups  1 | 2, 9, 10, 11
  new centres  1 and (2 + 9 + 10 + 11) / 4 = 8
round 2: 2 is nearer to 1 than to 8
  groups  1, 2 | 9, 10, 11
  first centre   (1 + 2) / 2 = 1.5
  second centre  (9 + 10 + 11) / 3 = 10
round 3: same groups, so stop

squared distance of each point to its centre:
0.25 + 0.25 + 1 + 0 + 1 = 2.5
```

[![Centres move from a random start to the middle of three clouds](../assets/clip.gif)](../assets/clip.mp4)

*Each dot takes the colour of its nearest centre (star). Blue and orange start in one cloud. The total squared distance falls from 863 in round 1 to 105 in round 5 and stays there.*

![The k-means loop](../assets/diagram-kmeans-loop.gif)

*The loop stops (green) when no centre moves.*

![PCA squeezes a flat cloud into two directions](../assets/diagram-pca-flow.gif)

*PCA finds the longest directions (purple), keeps two (green) and drops the thin one.*

![Elbow curve and PCA shares](../assets/fig-elbow-and-pca.gif)

*Left: the distance bends at 3 groups (orange dot). Right: two directions hold 99.9% of the spread.*

<details><summary>The math (optional)</summary>

Inertia is the sum over points of the squared distance to the assigned centre. Each round can only lower it.

PCA centres the data and takes its singular value decomposition. The squared singular values, divided by their total, are the shares of variance.

</details>

## Build It

One k-means round: assign, then move.

```python
# points 1, 2, 9, 10, 11 and centres 1, 2
lab = assign(X, c)  # groups 0, 1, 1, 1, 1
c = np.array([X[lab == j].mean(0) if np.any(lab == j) else c[j] for j in range(k)])  # 1, 8
```

PCA is one SVD call.

```python
# X: 90 rows of 3 numbers
_, s, vt = np.linalg.svd(X - X.mean(0), full_matrices=False)
ratio = s ** 2 / np.sum(s ** 2)  # 0.799, 0.200, 0.001
```

```bash
cd ai-engineering-in-motion
python3 -m pytest phases/05-machine-learning/02-finding-groups -q
python3 phases/05-machine-learning/02-finding-groups/code/main.py
```

## Use It

In practice you call `KMeans(n_clusters=3).fit(X)` and `PCA(n_components=2).fit(X)` from scikit-learn. Compare its centres with `kmeans()`.

Sources: [scikit-learn clustering](https://scikit-learn.org/stable/modules/clustering.html).

## Ship It

`outputs/skill-pick-k-and-check.md` checks the number of groups before trusting them.

## Exercises

1. Points sit at 2, 4, 10 and 12, and two centres start at 2 and 4. Run the rounds by hand. Where do the centres stop, and what is the total squared distance?
2. `code/main.py` prints 1140, 516, 105, 87, 71 and 62 for 1 to 6 groups. How much does each extra group save?
3. In `make_plane` in `code/main.py`, change `rng.normal(0, 0.1, (n, 3))` to `rng.normal(0, 1.0, (n, 3))`. How does the third share change, and why?

<details><summary>Answers</summary>

1. At 3 and 11, with total 1 + 1 + 1 + 1 = 4. After round 1 the centres are 2 and 26 / 3 = 8.67, so in round 2 the point 4 changes groups.
2. 624, 411, 18, 16 and 9. After 3 groups the saving nearly stops, so 3 fits.
3. From 0.001 to 0.061. More noise makes the thin sheet thicker, so the third direction matters more.

Site mission: it stops changing in round 2. Round 1 gives 150.5, and every later round gives 105.4.

</details>
