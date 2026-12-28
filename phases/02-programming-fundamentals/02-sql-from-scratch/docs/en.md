# SQL From Scratch

> Ask a table questions with SELECT, then build WHERE, JOIN and GROUP BY yourself.

**Type:** Build   **Prerequisites:** a little Python   **Time:** ~15 minutes

![Cover illustration for SQL From Scratch](../assets/cover.jpg)

*AI-generated illustration (Z-Image Turbo)*

## In Plain Words

A SQL query asks a table of rows a question. A join connects two tables through a shared id, like a class roll of student numbers with a second sheet that gives each number a name.

To print names beside scores, look up each number on the second sheet. Grouping then drops rows into one pile per name, and counting or averaging each pile gives one answer per name.

## Key Terms

- **Table**: rows and columns of data, where each row is one record.
- **Join**: connects rows of two tables whose key columns match.
- **Group by**: puts rows with the same value into one pile so each pile gets one result.
- **NULL**: a missing value. It is not zero, and comparisons with it are never true.
- **Index**: a lookup table built once, so a join finds each match without checking every pair.

## The Problem

Your training data lives in two tables: reviews with a length, and the names of their labels. Do positive or negative reviews run longer? Neither table says.

## The Concept

Most AI data lives in tables.

```text
samples
sid  words  label_id
 1   12     1
 2   31     2
 3    8     1
 4   25     3
 5   40     2
 6   15     1
 7   22     3
 8   35     2
 9    9     1
10   18     3
11   28     2
12   NULL   1
13   14     9

labels
label_id  name
1         positive
2         negative
3         neutral
```

[![Reviews flying to their label piles while counts grow](../assets/clip.gif)](../assets/clip.mp4)

*Green is positive, orange negative, blue neutral. Grey has no label.*

![The four steps of one SELECT](../assets/diagram-select-steps.gif)

*Table (blue), JOIN and GROUP BY (purple), COUNT and AVG (green).*

![A join looks each row up in an index](../assets/diagram-join-lookup.gif)

*Matched rows (green) join. Unmatched (red) drop or stay empty.*

![Reviews and average words per label](../assets/fig-group-by-label.gif)

*Positive reviews are most common (blue counts), negative ones longest (orange averages).*

<details><summary>The math (optional)</summary>

Negative averages (31 + 40 + 35 + 28) / 4 = 33.5 and neutral (25 + 22 + 18) / 3 = 21.7. Checking every pair of rows costs 13 × 3 = 39 comparisons, while one index and 13 lookups cost 3 + 13 = 16.

</details>

## Build It

```sql
SELECT l.name, COUNT(*), AVG(s.words) FROM samples s
JOIN labels l ON s.label_id = l.label_id
GROUP BY l.name ORDER BY l.name;
```

```text
name      COUNT(*)  AVG(s.words)
negative  4         33.5
neutral   3         21.666666666666668
positive  5         11.0
```

`s` and `l` are short table names. By hand, positive: `COUNT(*)` counts its rows: 5. `COUNT(words)` skips NULL: 4. `AVG` skips it too: (12 + 8 + 15 + 9) / 4 = 11.0.

`WHERE` filters rows first. Comparing with NULL is never true, so a `WHERE` on `words` drops row 12.

Row 13 points at label 9, which does not exist. `JOIN` (an inner join) drops it; `LEFT JOIN` keeps it with an empty name.

In Python, a row is a dict:

```python
def where(rows, keep):  # WHERE: keep the rows for which keep(row) is true
    return [r for r in rows if keep(r)]  # with r["words"] <= 20: 12, 31, 8 words -> 12, 8

def join(left, right, key, keep_left=False):  # left = samples, right = labels, key = "label_id"
    # {"sid": 1, "label_id": 1} -> {"sid": 1, "label_id": 1, "name": "positive"}
    index = {}
    for r in right:  # look-up table: key value -> rows of the right table
        index.setdefault(r[key], []).append(r)  # setdefault starts an empty list for a new key
    out = []
    for row in left:
        matches = index.get(row[key], [])
        out += [{**row, **r} for r in matches]  # {**row, **r} merges the two rows into one
        if not matches and keep_left:  # LEFT JOIN keeps the row and leaves the right columns empty
            out.append({**{c: None for r in right[:1] for c in r}, **row})
    return out

LABEL_OF = [1, 2, 1, 3, 2, 1, 3, 2, 1, 3, 2, 1, 9]  # label of each review; the mission edits the last one
```

`group_stats` averages each pile, skipping missing values. Tests compare it with real SQL in `sqlite3`.

```bash
cd ai-engineering-roadmap-guide
python3 -m pytest phases/02-programming-fundamentals/02-sql-from-scratch -q
python3 phases/02-programming-fundamentals/02-sql-from-scratch/code/main.py  # "sql :" is SQLite, "mine:" is our Python
```

## Use It

Python ships SQLite as `sqlite3`.

Sources: [SQLite SELECT syntax](https://www.sqlite.org/lang_select.html),
[the sqlite3 module](https://docs.python.org/3/library/sqlite3.html).

## Ship It

`outputs/skill-sql-sanity-check.md` checks joins and group-bys for lost rows, double counting and NULL traps.

## Exercises

1. How many reviews have 20 words or fewer? Count, then check with the first line below.
2. By hand, add `WHERE s.words <= 20` before `GROUP BY`. What changes?
3. Write SQL listing labels with no reviews, using `FROM labels l LEFT JOIN`. Put it in the second line.

```python
# add at the end of code/main.py
print(len(where(SAMPLES, lambda r: r["words"] is not None and r["words"] <= 20)))  # exercise 1
print(con.execute("""YOUR SQL""").fetchall())  # exercise 3
```

<details><summary>Answers</summary>

1. Six: rows 1, 3, 6, 9, 10 and 13.
2. Negative disappears. Neutral has 1 (18.0) and positive 4 (11.0).
3. It prints `[]`, because every label has reviews:

```sql
SELECT l.name FROM labels l
LEFT JOIN samples s
ON l.label_id = s.label_id
WHERE s.sid IS NULL;
```

Site mission: neutral has 4, averaging (25 + 22 + 18 + 14) / 4 = 19.75. The others stay.

</details>
