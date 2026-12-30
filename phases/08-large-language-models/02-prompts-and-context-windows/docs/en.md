# Prompts and Context Windows

> Test a prompt like an experiment, and see what a full context window throws away.

**Type:** Build   **Prerequisites:** Python basics   **Time:** ~15 minutes

![Cover illustration for Prompts and Context Windows](../assets/cover.jpg)

*AI-generated illustration (Z-Image Turbo)*

## In Plain Words

A model only works from the page you hand it. Two wordings of one request can give different results, so you try each on a few cases and keep the best scorer.

The page has a fixed size, like a desk that holds only so many sheets. When a new sheet arrives on a full desk, the oldest sheet goes in the bin. Anything only that sheet said is gone.

## Key Terms

- **Prompt**: the text you give a model, with instructions, examples and the question.
- **Evaluation**: running a prompt on cases with known answers and counting how many it gets right.
- **Context window**: the most text a model can read and write in one request, prompt and reply together.
- **Trimming**: dropping the oldest messages so a chat fits the window while keeping the system message.

## The Problem

A reworded prompt looks better after one question. In a long chat the assistant forgets your order number. What makes a prompt change real, and where did the number go?

## The Concept

A prompt change counts only if a test says so, and text outside the window is invisible.

```text
prompt test, 3 cases
bare 0 of 3, polite 0 of 3, strict 3 of 3

chat: system message 3 words, order number 6,
10 small-talk messages of 7, question 6
all: 3 + 6 + 10 x 7 + 6 = 85 words
the window holds 40

start with the system message:   3
newest first, the question:      3 + 6 = 9
small talk, four messages:       9 + 28 = 37
one more: 37 + 7 = 44, over 40, so stop
37 words kept, the order number is dropped
```

[![Chat messages arrive and the oldest are dropped from the window](../assets/clip.gif)](../assets/clip.mp4)

*Green: system message. Orange: order number, pale once dropped. Blue: kept. Gray: dropped. Finally the number is pinned in green.*

![Testing a prompt: answer, count matches, keep the best](../assets/diagram-prompt-test-loop.gif)

*Change one thing, rerun the cases, keep the highest score (green).*

![System, old and new messages competing for the window](../assets/diagram-window.gif)

*The system message (green) stays, and the oldest messages (red) go first.*

![Prompt scores and messages kept at each budget](../assets/fig-prompt-scores-and-budget.gif)

*Left: only strict passes. Right: the order number finally fits at the dashed orange line.*

<details><summary>The math (optional)</summary>

A prompt's score is hits divided by cases. The words kept are `s + m1 + m2 + ...`, with the system message `s` first and then messages from the newest back. The sum stops before it would pass the budget. The order message is the oldest, so it fits only from a budget of 85, the whole chat.

</details>

## Build It

`call_model` is a stand-in with fixed rules, not a real AI. `fit` keeps the system message, then walks back from the newest message.

```python
# score(PROMPTS["strict"]) -> 3, score(PROMPTS["bare"]) -> 0
def score(template):
    return sum(call_model(template.format(text=t)).strip() == want for t, want in CASES)

# fit(chat(), 40) -> 6 messages, 37 words
def fit(messages, budget):
    system, rest = messages[0], messages[1:]
    used = count(system["content"])  # 3
    if used > budget:
        raise ValueError(f"the system message alone is over the budget of {budget}")
    kept = []
    for msg in reversed(rest):  # newest first
        n = count(msg["content"])
        if used + n > budget:
            break
        kept.append(msg)
        used += n
    return [system] + kept[::-1], used
```

`pin` copies a fact into the system message, which `fit` never drops.

```bash
cd ai-engineering-in-motion
python3 -m pytest phases/08-large-language-models/02-prompts-and-context-windows -q
python3 phases/08-large-language-models/02-prompts-and-context-windows/code/main.py
```

## Use It

Swap `call_model` for a real API call and `count` for the provider's token counter. Compare prompt scores, then check which facts survive trimming.

Sources: [Anthropic prompt engineering](https://docs.anthropic.com/en/docs/build-with-claude/prompt-engineering/overview),
[context windows](https://docs.anthropic.com/en/docs/build-with-claude/context-windows),
[Lost in the Middle](https://arxiv.org/abs/2307.03172).

## Ship It

`outputs/skill-prompt-and-window-check.md` tests a prompt on cases and checks what a window drops.

## Exercises

1. With a budget of 60, how many small-talk messages fit, and how many words are used?
2. In `code/main.py`, change `Which country is mentioned?` to `Which country is mentioned? Name only.` What does `bare` score now, and what does the test lack?
3. If the order message is always kept too, how many small-talk messages fit a budget of 40?

<details><summary>Answers</summary>

1. 7. The system message and the question use 9, and 51 are left: 7 x 7 = 49. That makes 58 words.
2. 3 of 3, tied with strict. `best` prints bare, only because it comes first. A tie means you need more or harder cases.
3. 3. The three fixed messages use 3 + 6 + 6 = 15, and 25 are left: 3 x 7 = 21. Keeping the fact costs one small-talk message.

Site mission: at 84 it keeps 12 messages, 79 words, and says "I don't know". At 85 all 13 fit and it says 4417.

</details>
