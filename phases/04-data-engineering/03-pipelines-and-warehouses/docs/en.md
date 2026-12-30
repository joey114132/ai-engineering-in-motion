# Pipelines and Warehouses

> Move data from raw files to tables a question can be asked of, in steps you can safely rerun.

**Type:** Build   **Prerequisites:** Collect and Clean, basic SQL   **Time:** ~15 minutes

![Cover illustration for Pipelines and Warehouses](../assets/cover.jpg)

*AI-generated illustration (Z-Image Turbo)*

## In Plain Words

A shop's receipts arrive every day, and every day the same steps turn them into a sales summary. A pipeline is that routine, written down so it runs the same way each time.

Keep the untouched receipts first. If the summary rule has a mistake, fix the rule and rebuild from the receipts, instead of going back to the shop. A warehouse then stores the summaries in tables.

## Key Terms

- **ETL**: extract, transform, load. Reshape the data in code first, then store only the result.
- **ELT**: extract, load, transform. Store the raw data first, then reshape it inside the database with SQL.
- **Idempotent**: running it twice leaves the same result as running it once.
- **Fact table**: a table of measured events or totals, such as money spent per day.
- **Dimension table**: a small table of names that facts point to, such as users.

## The Problem

Six raw purchase rows arrive, and one amount says "x". You want daily totals per user and one query that answers "how much did each user spend?". Rerunning the job tomorrow must not double anything.

## The Concept

A pipeline is extract, load and transform, written so a rerun is harmless.

```text
raw rows (user, amount, day)
ana  10.5  day 1  -> keep
bo   x     day 1  -> reject, x counts as 0
ana  4.5   day 1  -> keep
cy   7     day 2  -> keep
ana  4.5   day 2  -> keep
bo   3     day 2  -> keep

daily totals (6 - 1 = 5 rows make 4 totals)
ana  day 1: 10.5 + 4.5 = 15
ana  day 2: 4.5
bo   day 2: 3
cy   day 2: 7

ana over both days: 15 + 4.5 = 19.5
```

[![Raw rows travel through SQL into daily totals](../assets/clip.gif)](../assets/clip.mp4)

*Blue copies reach the SQL gate. The bad row turns orange and drops out. Four totals turn green.*

![ETL reshapes before loading and ELT after](../assets/diagram-etl-vs-elt.gif)

*ELT keeps a raw copy (yellow), so a fixed rule can be rerun.*

![Raw table to fact table joined with the user dimension](../assets/diagram-warehouse-star.gif)

*Facts (green) hold the numbers and dimensions (blue) hold the names.*

![Rows left at each stage and total spend per user](../assets/fig-rows-and-spend.gif)

*Six raw rows become four daily rows and three users (orange).*

<details><summary>The math (optional)</summary>

For each pair (user, day), `total` is the sum of the amounts above 0. Summing again per user gives ana 19.5, bo 3 and cy 7. The SQL job and the Python job give the same 4 daily rows.

</details>

## Build It

Load the file untouched, tagged with a batch. Reloading a batch replaces it, so a rerun never duplicates rows.

```python
import csv, io

# load_raw(con, RAW_CSV, "b1") -> 6
# run it again: still 6 rows in raw_events, not 12
def load_raw(con, text, batch):
    con.execute("CREATE TABLE IF NOT EXISTS raw_events(batch TEXT, user TEXT, amount TEXT, ts TEXT)")
    con.execute("DELETE FROM raw_events WHERE batch = ?", (batch,))
    rows = list(csv.reader(io.StringIO(text)))[1:]  # skip the header line
    con.executemany("INSERT INTO raw_events VALUES (?, ?, ?, ?)", [(batch, *r) for r in rows])
    return len(rows)
```

One SQL statement rebuilds the totals from raw, so it can be rerun at any time.

```python
# in: 6 raw rows, x casts to 0 and is dropped
# out: 4 daily rows such as (ana, 2026-01-01, 15.0)
con.execute("CREATE TABLE IF NOT EXISTS daily_spend(user TEXT, day TEXT, total REAL, PRIMARY KEY (user, day))")
con.execute("DELETE FROM daily_spend")
con.execute("INSERT INTO daily_spend SELECT user, ts, SUM(CAST(amount AS REAL)) "
            "FROM raw_events WHERE CAST(amount AS REAL) > 0 GROUP BY user, ts")
```

`etl_python()` does the same job in Python, and `build_warehouse()` adds `dim_user` and `fact_spend`.

```bash
cd ai-engineering-in-motion
python3 -m pytest phases/04-data-engineering/03-pipelines-and-warehouses -q
python3 phases/04-data-engineering/03-pipelines-and-warehouses/code/main.py
```

## Use It

Production pipelines add a scheduler and a real warehouse but keep the shape: raw, transform, serve. Compare `etl_python()` with the SQL result on the same file.

Sources: [SQLite documentation](https://www.sqlite.org/docs.html),
[Python sqlite3](https://docs.python.org/3/library/sqlite3.html).

## Ship It

`outputs/skill-rerunnable-pipeline.md` checks that a pipeline keeps raw data and survives a rerun.

## Exercises

1. Batch b2 brings one row: bo, 2, day 2. Which totals change?
2. A new rule also rejects amounts above 10. Find ana's total. Must you refetch the file?
3. Add a `dim_day` table with one row per day. How many rows, and what replaces the day in `fact_spend`?

<details><summary>Answers</summary>

1. Only bo changes: 3 + 2 = 5 on day 2, so 5 in all. There are still 4 daily rows.
2. 9. The 10.5 is rejected, which leaves 4.5 + 4.5. No: the raw rows are still stored, so rerun the SQL.
3. 2 rows. `fact_spend` stores a day id that points to `dim_day`, just as `user_id` points to `dim_user`.

Site mission: 2 rows are rejected, the `x` row and the `-2` row. Raw rises to 7, and the 4 daily totals stay the same.

</details>
