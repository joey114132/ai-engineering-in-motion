# Tables and Plots

> Read a table into columns, group it, and see why a plot shows what an average hides.

**Type:** Build   **Prerequisites:** Arrays That Think in Bulk   **Time:** ~15 minutes

![Cover illustration for Tables and Plots](../assets/cover.jpg)

*AI-generated illustration (Z-Image Turbo)*

## In Plain Words

An average is a one-line summary of a crowd. Two classes can both average the same mark while one is full of similar students and the other is split between stars and strugglers.

A plot puts every student on the page, so you see the split at once.

## Key Terms

- **Table**: rows of records, each holding one value per named field.
- **CSV**: a table saved as plain text, one row per line, with commas between cells.
- **Column**: all the values of one named field, such as accuracy.
- **Group by**: split rows by a key, such as the model name, and handle each group separately.
- **Distribution**: how the values of one column are spread out. Spread is how far they usually sit from their average.
- **Histogram**: bars that count how many values fall in each equal-width range.

## The Problem

Two AI models took the same test several times, and accuracy is the share of right answers. Each try, or run, is one row, and both models average eighty percent. Run 17 has no score, so are the models equally good?

```text
run,model,acc
1,A,0.77
2,B,0.60
3,A,0.79
4,B,0.98
...
17,B,
```

## The Concept

Most data arrives as tables. The scores, sorted:

```text
A: 0.77 0.79 0.79 0.80 0.80 0.81 0.82 0.82   sum 6.40, mean 0.80
B: 0.60 0.61 0.62 0.63 0.97 0.98 0.99 1.00   sum 6.40, mean 0.80
```

[![Two equal mean bars, then each run dropping in as a dot](../assets/clip.gif)](../assets/clip.mp4)

*Equal bars, but B's runs are low or high. Axis starts at 0.5.*

![From a table to a picture](../assets/diagram-table-to-picture.gif)

*Summarize for one number, and plot to see the values.*

![Choosing a picture for a question](../assets/diagram-pick-a-plot.gif)

*Pick the picture by the question, not by habit.*

![Mean bars against every run](../assets/fig-mean-vs-runs.gif)

*Left: identical means. Right: every run, with B in two clusters. Axes start at 0.5.*

Histogram counts per 0.05 range, 0.60 to 1.00:

```text
A: 0 0 0 3 5 0 0 0
B: 4 0 0 0 0 0 0 4
```

Sorted, B's scores jump from 0.63 to 0.97. That widest gap is 0.34, against 0.02 for A. Spread is 0.016 for A and 0.185 for B.

<details><summary>The math (optional)</summary>

Model A's eight scores sum to 6.40, so its mean is 6.40 / 8 = 0.80. Model B's eight valid scores also sum to 6.40, giving 0.80, because its blank run is skipped rather than counted as zero.

The widest gap between neighbouring sorted scores is 0.02 for A and 0.34 for B. A's spread is under 0.02 and B's is over 0.15.

</details>

## Build It

`read_table` makes one array per column. An empty cell becomes NaN, meaning "no number here". `group` drops NaN, because counting it as 0 would lower B's mean.

```python
def group(t: dict[str, np.ndarray], by: str, col: str) -> dict[str, np.ndarray]:
    vals = t[col]
    # for each model name: its rows, and (&) not (~) blank
    return {str(k): vals[(t[by] == k) & ~np.isnan(vals)] for k in sorted(set(t[by]))}

def counts(v: np.ndarray, lo: float = 0.6, hi: float = 1.0, bins: int = 8) -> np.ndarray:
    return np.histogram(v, bins=bins, range=(lo, hi))[0]

t = read_table(CSV)
high = where(t, t["acc"] > 0.9)  # keep only the rows above 0.9
```

Call `group(t, "model", "acc")` to split by model. `summary` gives mean and spread, and `biggest_gap` finds the widest gap.

```bash
cd ai-engineering-roadmap-guide
python3 -m pytest phases/03-python-for-ai/02-tables-and-plots -q
python3 phases/03-python-for-ai/02-tables-and-plots/code/main.py
```

## Use It

pandas groups the same table, and matplotlib plots it. Install both with `pip install pandas matplotlib`.

```python
import matplotlib.pyplot as plt
import pandas as pd
df = pd.read_csv(io.StringIO(CSV))  # add this block at the end of code/main.py, where io and CSV exist
print(df.groupby("model")["acc"].mean())
plt.scatter(df["model"], df["acc"])
plt.show()
```

Sources: [pandas groupby](https://pandas.pydata.org/docs/user_guide/groupby.html),
[matplotlib scatter](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.scatter.html).

## Ship It

`outputs/skill-plot-before-you-trust.md` checks a summary table against a plot before a conclusion is written.

## Exercises

1. In `code/main.py`, change the line `17,B,"""` to `17,B,0.50"""`. Predict B's new mean, then run it.
2. Use `where` to keep only runs above 0.9 and count them per model.
3. In `code/main.py`, change `counts(v)` to `counts(v, bins=4)`. What is still visible?

For exercise 2, add this at the end of `code/main.py`:

```python
t = read_table(CSV)
print(group(where(t, t["acc"] > 0.9), "model", "acc"))
```
