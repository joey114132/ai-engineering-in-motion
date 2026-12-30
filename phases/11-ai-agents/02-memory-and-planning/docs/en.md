# Memory and Planning

> Give an agent a memory that recalls the right facts, and a plan that runs steps in order and survives a failure.

**Type:** Build   **Prerequisites:** The Agent Loop   **Time:** ~15 minutes

![Cover illustration for Memory and Planning](../assets/cover.jpg)

*AI-generated illustration (Z-Image Turbo)*

## In Plain Words

An agent that forgets everything after each message is like a cook with no notebook. A notebook lets it look up what it learned yesterday, and a recipe tells it which step comes first.

Memory answers "what do I already know?", and a plan answers "what do I do next, and what if a step fails?"

## Key Terms

- **Short-term memory**: the recent messages that fit inside the model's window. Older ones fall out.
- **Long-term memory**: facts saved outside the conversation, which the agent searches when a question needs them.
- **Recall**: finding the saved facts that matter for the current question.
- **Plan**: a list of steps, where some steps need others to finish first.
- **Retry**: running a failed step again before giving up.

## The Problem

A user once said they prefer Python, and a week later asks which language to use for a script. Agents cannot keep every old message, so how is that fact found? And what if a step fails?

## The Concept

Recall scores each saved fact, and a plan runs each step only after the steps it needs.

```text
question words that count, at time 4:
language, user, prefer, script

"prefers Python over Java for scripts", age 4
shares user, prefer, script:  3 / 4 = 0.75
recent bonus:  0.3 x 0.5 = 0.15
score:  0.75 + 0.15 = 0.90

"likes short answers", age 1
shares user:  1 / 4 = 0.25
recent bonus:  0.3 x 0.84 = 0.25
score:  0.25 + 0.25 = 0.50

plan: load ok, clean ok, stats ok,
train fail, train ok, report ok
5 steps, 6 runs, one retry
```

[![Plan steps light up and a failing step retries](../assets/clip.gif)](../assets/clip.mp4)

*Green passed, train (orange) failed once. Best memory blue, others gray. Scored question adds "for scripts".*

![How a memory is recalled](../assets/diagram-recall.gif)

*Facts are scored (blue), and the top two go to the model (green).*

![A plan runs in dependency order](../assets/diagram-plan.gif)

*Report (green) waits for both train (yellow) and stats (blue).*

![Fact scores and plan runs](../assets/fig-recall-and-plan.gif)

*Left: shared words (blue) plus recent bonus (green). Right: passed (green), failed (orange), skipped (gray).*

<details><summary>The math (optional)</summary>

A fact's score is relevance plus a recency bonus. Relevance is the share of the question's words that the fact contains. The bonus is 0.3 × 0.5^(age / 4), so it halves every four time units: 0.15 at age 4 and 0.075 at age 8.

The window keeps the newest messages whose total word count fits the budget.

</details>

## Build It

`Memory.scores` rewards overlap first and recency second. A fact with no overlap gets no score, however new it is.

```python
# inside class Memory
# scores(question, now=4) -> 0.90 Python, 0.43 peanuts, 0.50 short answers
def scores(self, query, now, half_life=4.0):
    q, out = words(query), []
    for it in self.items:
        if rel := len(q & words(it["text"])) / len(q):  # 0 shared words: skipped
            out.append((rel + 0.3 * 0.5 ** ((now - it["t"]) / half_life), it["text"]))
    return out
```

`run_plan` walks the steps in dependency order. It retries a failed step and skips a step whose needs never succeeded.

```python
# train fails once -> ("train", 1, "fail"), ("train", 2, "ok")
def run_plan(plan, acts, retries=1):
    ok, trace = set(), []
    for step in TopologicalSorter(plan).static_order():
        if not all(d in ok for d in plan[step]):  # a needed step never passed
            trace.append((step, 0, "skipped"))
            continue
        for attempt in range(1, retries + 2):     # 1 try + 1 retry
            try:
                acts[step]()
            except RuntimeError:
                trace.append((step, attempt, "fail"))
            else:
                trace.append((step, attempt, "ok"))
                ok.add(step)
                break
    return trace
```

```bash
cd ai-engineering-in-motion
python3 -m pytest phases/11-ai-agents/02-memory-and-planning -q
python3 phases/11-ai-agents/02-memory-and-planning/code/main.py
```

## Use It

Real agents store facts as embeddings and recall them by meaning, as in the RAG phase. LangGraph describes an agent as a graph of steps, much like our plan.

Sources: [LangGraph documentation](https://langchain-ai.github.io/langgraph/), [Python graphlib](https://docs.python.org/3/library/graphlib.html).

## Ship It

`outputs/skill-agent-memory-plan-check.md` reviews an agent's memory and plan for recall limits, retries and blocked steps.

## Exercises

1. A fact shares 2 of a question's 4 words and is 8 time units old. What is its score?
2. In `code/main.py`, change `["train", "stats"]}` to `["train", "stats"], "deploy": ["report"]}` and `fail_train=1` to `fail_train=9`. Which steps are skipped?
3. Messages have 3, 2 and 4 words, oldest first. Which does `window` keep with a budget of 5?

<details><summary>Answers</summary>

1. 0.5 + 0.3 x 0.25 = 0.575. Age 8 is two half-lives, so the bonus is halved twice.
2. `report` and `deploy`. Train fails twice, report needs train, and deploy needs report. Stats still runs.
3. Only the newest, 4 words. Adding the 2-word one would make 6, over 5.

Site mission: 0.43 and 0.50 move to 0.53 and 0.54. Both share one word and differ only in age. With a slow half-life, age hardly matters.

</details>
