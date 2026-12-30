# How a GPT Writes

> Watch a language model write by scoring every next word, drawing one, and repeating.

**Type:** Build   **Prerequisites:** Python basics, probability   **Time:** ~15 minutes

![Cover illustration for How a GPT Writes](../assets/cover.jpg)

*AI-generated illustration (Z-Image Turbo)*

## In Plain Words

A language model writes like drawing word cards from a bag. Likelier next words have more copies in the bag. You draw one, write it down, and draw again.

Temperature changes the bag. A low temperature removes copies of unlikely cards, so the same words keep coming back. A high temperature adds copies, so odd words appear and the text drifts.

## Key Terms

- **Token**: a piece of text the model reads and writes, often a word or part of a word.
- **Logit**: the raw score a model gives each possible next token. Higher means likelier.
- **Temperature**: a dial that flattens the next-token probabilities when high and sharpens them when low.
- **Parameter**: one learned number inside the model. Counting them tells you its memory size.

## The Problem

A chat assistant answers one word at a time, and the same question can get different answers. Why does it sometimes repeat itself and sometimes ramble? How big is the thing doing this?

## The Concept

Every GPT answer is one loop, so the loop explains repetition, rambling and size.

```text
after "the" in the text:
cat 2 times, dog 2, mat 1, log 1, total 6

temperature 1, plain shares
cat 2 / 6 = 0.33     mat 1 / 6 = 0.17

temperature 0.5 squares the counts
4, 4, 1, 1, total 10
cat 4 / 10 = 0.4     mat 1 / 10 = 0.1

temperature 2 takes square roots
1.41, 1.41, 1, 1, total 4.82
cat 1.41 / 4.82 = 0.29   mat 1 / 4.82 = 0.21

GPT-2 small, one table: a row per token
50,257 tokens x 768 numbers = 38,597,376
```

[![Words appear one at a time as probability bars are drawn](../assets/clip.gif)](../assets/clip.mp4)

*A fully grown bar shows the chance of that next word. Then the drawn word turns orange.*

![The loop: score, probabilities, draw, append](../assets/diagram-write-loop.gif)

*Five steps repeat for every new token. The random draw (green) picks it.*

![Parameters by part in GPT-2 small](../assets/diagram-where-params.gif)

*The MLPs (red) hold the most numbers, and the token table (blue) is the biggest single table.*

![Next-word probabilities at three temperatures](../assets/fig-temperature.gif)

*Cat and dog (orange) are the likeliest. A low temperature favours them, and a high one lifts log and mat (blue).*

<details><summary>The math (optional)</summary>

Softmax with temperature `T` turns scores `z` into `p_i = exp(z_i / T) / sum_j exp(z_j / T)`. A count of 2 has score ln 2, so `exp(ln 2 / 0.5)` is 2 squared.

GPT-2 small has 12 blocks of width 768, and its 50,257 tokens are word pieces. Each block holds 2,362,368 in attention and 4,722,432 in its MLP. The total is 124,439,808.

</details>

## Build It

Tokens come from greedy longest match, and each step turns counts into probabilities.

```python
# scores ln 2, ln 2, 0, 0 with T=0.5 -> 0.4, 0.4, 0.1, 0.1
def softmax(logits, T=1.0):
    top = max(logits)
    e = [math.exp((z - top) / T) for z in logits]
    return [x / sum(e) for x in e]

# generate("the", 9, seed=4)[0]
# -> the cat sat on the cat sat on the log
def generate(start, n, T=1.0, seed=0):
    rng, words, steps = random.Random(seed), [start], []
    for _ in range(n):
        p = softmax(next_logits(words[-1]), T)
        words.append(rng.choices(VOCAB, p)[0])  # draw one word, likelier ones more often
        steps.append(p)
    return words, steps
```

`gpt_parts()` adds up the weights and biases of each part.

```bash
cd ai-engineering-in-motion
python3 -m pytest phases/08-large-language-models/01-how-a-gpt-writes -q
python3 phases/08-large-language-models/01-how-a-gpt-writes/code/main.py
```

## Use It

Compare `tokenize` with `tiktoken`, and `gpt_params()` with `sum(p.numel() for p in model.parameters())` on the GPT-2 model. Counts differ by library.

Sources: [GPT-2 in Transformers](https://huggingface.co/docs/transformers/model_doc/gpt2), [tiktoken](https://github.com/openai/tiktoken).

## Ship It

`outputs/skill-token-and-size-check.md` estimates tokens and parameters before you pick a model.

## Exercises

1. After "drink", a text has tea 3 times and milk once. What are their chances at temperature 1 and at 0.5?
2. In `code/main.py`, change `sat on the log .` to `sat on the mat .`. What are the chances after "the" now?
3. Change `d: int = 768` to `d: int = 1536`. Does the total double?

<details><summary>Answers</summary>

1. At 1: 3/4 = 0.75 and 1/4 = 0.25. At 0.5 the squares are 9 and 1, so 0.9 and 0.1.
2. Cat, dog and mat follow twice each, so 0.33 each. Log is gone.
3. No, it grows about 3.4 times, to 418,748,928. The token and position tables only double, but attention and the MLPs grow about four times, since both sides of their weight tables double.

Site mission: at 0.1 neither word appears. At 3, mat appears 8 times and log twice.

</details>
