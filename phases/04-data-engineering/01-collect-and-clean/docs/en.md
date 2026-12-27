# Collect and Clean

> Gather data politely, then fix it by clear written rules before any model sees it.

**Type:** Build   **Prerequisites:** basic Python (lists, dicts, functions), not taught here   **Time:** ~15 minutes

![Cover illustration for Collect and Clean](../assets/cover.jpg)

*AI-generated illustration (Z-Image Turbo)*

## In Plain Words

Cleaning data is like tidying a class survey before you add up the answers. One student wrote "n/a" for age, another typed an age no person can have, and one form was handed in twice.

If you add up the sheet as it is, the repeated form counts twice and the impossible age drags the average up. A cleaning rule fixes each problem the same way.

## Key Terms

- **robots.txt**: a file where a site says which paths automated visitors may fetch. A polite collector reads it first.
- **Duplicate**: a row repeated exactly. Keeping every copy makes one fact count twice.
- **Missing value**: a cell with no usable answer. Keep it empty, never turn it into 0.
- **Normalise**: give one thing one spelling, so stray spaces and capital letters in a city name become one name.

## The Problem

A model learns whatever the table says, mistakes included. Your table has a repeated row, text where numbers belong, an age of 410 and four spellings of two cities. How do you fix it without hiding what you changed?

## The Concept

Collection decides what data exists; cleaning decides whether to trust it.

[![A messy table fixed one step at a time](../assets/clip.gif)](../assets/clip.mp4)

*The counts follow each step.*

![Ask robots.txt before fetching a page](../assets/diagram-polite-fetch.gif)

*Check the rules first.*

![Four cleaning steps in order](../assets/diagram-cleaning-steps.gif)

*Each step applies one rule to every row.*

![Counts of rows, missing ages and city spellings after each step](../assets/fig-counts-by-step.gif)

*Missing ages rise from 0 to 3 because the problems stop hiding as text.*

Why not 0? Ages 34 and 29 average 31.5. Add three zeros: 12.6.

<details><summary>The math (optional)</summary>

The raw table has 6 rows. Dropping the repeat leaves 5. The ages `"n/a"`, `"410"` and `"-1"` all become missing, so missing ages go from 0 to 3. Four spellings of a city (`" Seoul"`, `"busan"`, `"SEOUL "`, `"Busan"`) collapse to 2 names, Seoul and Busan.

Cleaning is idempotent: `clean(clean(x)) == clean(x)`. That is why you can rerun a pipeline safely.

</details>

## Build It

robots.txt is just a text file, so type one and check it offline. After a download, `titles(html)` in `main.py` reads the link text inside the page's `<h2>` headings.

```python
from urllib import robotparser  # built into Python, reads robots.txt

def can_fetch(robots_txt, url, agent="learner"):  # agent: your collector's name
    rp = robotparser.RobotFileParser()
    rp.parse(robots_txt.splitlines())  # one rule per line
    return rp.can_fetch(agent, url)

rules = "User-agent: *\nDisallow: /private/"
can_fetch(rules, "https://example.com/blog/a")     # True
can_fetch(rules, "https://example.com/private/a")  # False
```

`clean(rows)` runs four small functions in order. An unreadable cell becomes `None`, and one city is blank from the start. Running `clean` twice gives the same table as once.

```python
RAW = [
    {"id": 1, "age": "34", "city": " Seoul"},
    {"id": 2, "age": "n/a", "city": "busan"},
    {"id": 2, "age": "n/a", "city": "busan"},
    {"id": 3, "age": "29", "city": "SEOUL "},
    {"id": 4, "age": "410", "city": None},
    {"id": 5, "age": "-1", "city": "Busan"},
]

def drop_duplicates(rows):  # keep a row only if no earlier row is the same
    return [r for i, r in enumerate(rows) if r not in rows[:i]]

def to_number(text):
    try:                 # if float() fails, run the except part
        return float(text)
    except (TypeError, ValueError):
        return None

def valid_age(x):
    return x if x is not None and 0 <= x <= 120 else None

def tidy_city(c):  # strip: cut outer spaces; title: capital first letter
    return None if c is None else c.strip().title()
```

The program prints the counts for the raw table and after each step:

```text
0 {'rows': 6, 'missing_ages': 0, 'missing_cities': 1, 'spellings': 4}
1 {'rows': 5, 'missing_ages': 0, 'missing_cities': 1, 'spellings': 4}
2 {'rows': 5, 'missing_ages': 1, 'missing_cities': 1, 'spellings': 4}
3 {'rows': 5, 'missing_ages': 3, 'missing_cities': 1, 'spellings': 4}
4 {'rows': 5, 'missing_ages': 3, 'missing_cities': 1, 'spellings': 2}
```

```bash
cd ai-engineering-roadmap-guide
python3 -m pytest phases/04-data-engineering/01-collect-and-clean -q
python3 phases/04-data-engineering/01-collect-and-clean/code/main.py
```

## Use It

In pandas, `drop_duplicates` removes repeats, `to_numeric(errors="coerce")` blanks what is not a number, and `str.strip().str.title()` trims spaces and capitalises words.

Sources: [RFC 9309, Robots Exclusion Protocol](https://www.rfc-editor.org/rfc/rfc9309),
[pandas missing data](https://pandas.pydata.org/docs/user_guide/missing_data.html).

## Ship It

`outputs/skill-clean-a-table.md` lists the checks to run on any new table before modelling.

## Exercises

1. Add a row with age `"120"` and predict whether `valid_age` keeps it.
2. Change `valid_age` to turn bad ages into 0 and see what happens to an average.
3. Write a `robots.txt` that blocks `/blog/` and test `can_fetch` on one blog URL.

```python
# exercise 2: add at the end of code/main.py to see the average
a = [r["age"] for r in clean(RAW) if r["age"] is not None]
print(sum(a) / len(a))
```
