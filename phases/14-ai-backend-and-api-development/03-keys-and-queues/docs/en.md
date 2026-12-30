# Keys and Queues

> Let only the right callers in, and keep slow work from being lost when a worker dies.

**Type:** Build   **Prerequisites:** Streaming Tokens   **Time:** ~15 minutes

![Cover illustration for Keys and Queues](../assets/cover.jpg)

*AI-generated illustration (Z-Image Turbo)*

## In Plain Words

A hotel gives each guest a key card. The desk keeps no copy, only a way to check that a card is real. A card for your room is turned away at the staff door.

Slow work is like a kitchen ticket. The waiter writes it and returns to the table. A ticket pinned to a board survives if the cook walks off.

## Key Terms

- **Hash**: a fixed-length fingerprint of a text that cannot be turned back into the text.
- **API key**: a long random secret a caller sends to prove who it is. The server keeps only its hash.
- **Background job**: slow work that is saved and done after the reply, so the caller is not kept waiting.
- **Lease**: a time limit during which one worker owns a job. If the limit passes, the job is free again.
- **Retry**: running a failed job again, with a limit on how many tries are allowed.

## The Problem

An open endpoint lets anyone spend your model budget. And a request that takes a minute cannot hold a connection open. Where do you check the caller, and where does slow work wait so a crash does not lose it?

## The Concept

Real AI APIs check a key on every request and push slow work into a queue, so one bad caller or one crashed worker does not take everything down.

```text
six jobs, the worker dies holding job 3

queue in memory: jobs 1, 2 done, 3 to 6 lost
queue in a database, with a 5 s lease:
time   what happens
 0 s   jobs 1 and 2 done
 0 s   job 3 taken, try 1, lease ends at 5 s
       the worker dies
10 s   10 is past 5, so job 3 is free again
10 s   job 3 taken, try 2, done
10 s   jobs 4, 5, 6 done: 6 of 6

checking a key that may only read
no key       GET    401  who are you?
right key    GET    200
right key    POST   403  not allowed
```

[![A worker dies holding job 3; the database queue retries it and finishes all six](../assets/clip.gif)](../assets/clip.mp4)

*Green jobs are done, yellow is held by the worker, orange is lost, and gray waits.*

![The checks that decide 401, 403 or 200](../assets/diagram-keys.gif)

*Each "no" ends in a red code. Two yeses reach green.*

![A request saves a job and replies at once](../assets/diagram-queue.gif)

*The reply (green) goes out at once. The job waits in the database (purple) for a worker (yellow).*

![Jobs finished or lost after a worker crash](../assets/fig-crash-survival.gif)

*Green jobs finished, orange jobs were lost.*

<details><summary>The math (optional)</summary>

A SHA-256 hash is 256 bits, written as 64 hexadecimal characters, so every stored key looks the same length. Guessing a key from its hash means trying keys until one matches.

</details>

## Build It

Compare hashes with `hmac.compare_digest`, which takes the same time wherever the strings differ.

```python
SCOPES = {"read": {"GET"}, "write": {"GET", "POST"}}

# store holds hashes, never keys: {hash_key(key): "read"}
# authorize(store, "GET", None) -> 401   (store, "POST", key) -> 403
def authorize(store, method, key):
    h = hash_key(key or "")
    scope = next((s for k, s in store.items() if key and hmac.compare_digest(k, h)), None)
    return 401 if scope is None else 200 if method in SCOPES[scope] else 403

# claim(c, now=0) -> (3, "job 3", 1)   claim(c, now=10) -> (3, "job 3", 2)
def claim(c, now, lease=5.0):
    row = c.execute("SELECT id, payload, tries FROM jobs WHERE state='queued' OR (state='running' AND lease<=?) ORDER BY id LIMIT 1", (now,)).fetchone()
    if row is None:
        return None                       # nothing to do
    if row[2] >= MAX_TRIES:               # tried too often: give up on this one
        _do(c, "UPDATE jobs SET state='dead' WHERE id=?", row[0])
        return claim(c, now, lease)
    _do(c, "UPDATE jobs SET state='running', lease=?, tries=tries+1 WHERE id=?", now + lease, row[0])
    return row[0], row[1], row[2] + 1
```

A job moves from queued to running with an expiry time. A later `claim` may take a running job only after that time.

```bash
cd ai-engineering-in-motion
python3 -m pytest phases/14-ai-backend-and-api-development/03-keys-and-queues -q
python3 phases/14-ai-backend-and-api-development/03-keys-and-queues/code/main.py
```

## Use It

FastAPI has a security guide and a `BackgroundTasks` feature that runs work after the reply is sent. Celery is a distributed task queue for work that must outlive one process.

Sources: [FastAPI security](https://fastapi.tiangolo.com/tutorial/security/),
[FastAPI background tasks](https://fastapi.tiangolo.com/tutorial/background-tasks/),
[Celery documentation](https://docs.celeryq.dev/en/stable/).

## Ship It

`outputs/skill-secure-an-ai-api.md` checks key storage, status codes and queue survival.

## Exercises

1. Eight jobs wait, and the worker dies holding job 6. How many jobs does each queue finish?
2. In `code/main.py`, change `MAX_TRIES = 3` to `MAX_TRIES = 1`. What happens to job 3?
3. Change `{hash_key(key): "read"}` to `{hash_key(key): "write"}`. Which printed code changes?

<details><summary>Answers</summary>

1. Memory finishes 5 and loses 3. The database finishes all 8, with job 6 on its second try.
2. It is marked dead: `{'dead': 1, 'done': 5}`. Its one try ended in the crash.
3. The last one: POST gives 200 instead of 403. The label still says "read key".

Site mission: 4, because jobs 1 to 4 were done. The database still finishes all 6, and job 5 needs 2 tries.

</details>
