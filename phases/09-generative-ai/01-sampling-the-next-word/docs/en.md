# Sampling the Next Word

> Turn next-word probabilities into text, and see why greedy loops and filters keep sampling sane.

**Type:** Build   **Prerequisites:** probability, softmax   **Time:** ~15 minutes

![Cover illustration for Sampling the Next Word](../assets/cover.jpg)

*AI-generated illustration (Z-Image Turbo)*

## In Plain Words

A model gives each next word a probability, and you decide how to pick. Always taking the top word is like ordering the same dish daily, and it soon loops.

Drawing by chance adds variety, but a rare word can win now and then. So you first cross unlikely words off the menu. Top-k keeps a fixed number of words, and top-p keeps enough to cover most of the probability.

## Key Terms

- **Greedy decoding**: always taking the single most likely next token. It is fast but tends to loop.
- **Temperature**: a dial that flattens the probabilities when high and sharpens them when low.
- **Top-k**: keep only the k likeliest tokens, then draw among them.
- **Top-p**: keep the fewest likeliest tokens whose probabilities add up to p, then draw among them.

## The Problem

A greedy model answers "the" with "the cat the cat the cat". Plain sampling avoids the loop, but now and then it picks a word that makes no sense. How do you keep variety without nonsense?

## The Concept

Decoding is a filter between the probabilities and the draw, and where you cut decides loops or nonsense.

```text
next word after "The weather today is"
          chance   running total
sunny     0.405    0.405
cloudy    0.246    0.651
rainy     0.149    0.800
warm      0.090    0.890
cold      0.067    0.957
windy, purple, banana: the rest

top-p 0.9
4 words reach 0.890, not enough
5 words reach 0.957, so keep 5
divide by 0.957 so they add up to 1 again
sunny: 0.405 / 0.957 = 0.42

top-k 3: always keep 3 words
```

[![Probability bars turn gray from the tail as top-p grows](../assets/clip.gif)](../assets/clip.mp4)

*Blue bars are kept, gray ones cut. The solid orange line is the running total, the dashed one p.*

![Scores, temperature, softmax, cut, draw](../assets/diagram-pipeline.gif)

*Sampling cuts the tail (yellow), then draws (green). Greedy skips the draw.*

![Greedy repeats a pair while sampling varies](../assets/diagram-greedy-vs-sampling.gif)

*With the same odds, greedy (red) repeats 93% of its word pairs and top-p (green) 47%.*

![Words kept by top-p, and repeat share by method](../assets/fig-cutoff-and-repeats.gif)

*Left: sure model (orange) keeps fewer words than unsure (blue). Right: greedy repeats most; top-p averages 20 runs.*

<details><summary>The math (optional)</summary>

Each word has a score `z`, and softmax turns scores into probabilities: `p_i = exp(z_i / T) / sum_j exp(z_j / T)`. Sunny scores 3.0 and cloudy 2.5, so at `T = 1` sunny is `exp(0.5)` = 1.65 times as likely, which matches 0.405 / 0.246.

</details>

## Build It

`top_p` walks from the likeliest word down until the running total reaches `q`, then renormalizes the survivors.

```python
# top_p([0.6, 0.3, 0.1], 0.8) -> 0.667, 0.333, 0
def top_p(p, q):
    keep, total = set(), 0.0
    for i in sorted(range(len(p)), key=lambda i: -p[i]):
        keep.add(i)
        total += p[i]   # 0.6, then 0.9
        if total >= q:  # 0.9 reaches 0.8, so stop
            break
    return renorm([x if i in keep else 0.0 for i, x in enumerate(p)])
```

`generate` applies temperature, the filters, and either the best word or a random draw.

```bash
cd ai-engineering-in-motion
python3 -m pytest phases/09-generative-ai/01-sampling-the-next-word -q
python3 phases/09-generative-ai/01-sampling-the-next-word/code/main.py
```

## Use It

Transformers exposes the same dials as `do_sample`, `temperature`, `top_k` and `top_p` in `generate`. Compare your values there with the lesson.

Sources: [text generation strategies](https://huggingface.co/docs/transformers/generation_strategies),
[Neural Text Degeneration](https://arxiv.org/abs/1904.09751).

## Ship It

`outputs/skill-sampling-settings.md` picks decoding settings for a task and explains the trade-off.

## Exercises

1. Four words have chances 0.5, 0.3, 0.15 and 0.05. How many does top-p keep at 0.7, and at 0.9?
2. After "the" come cat 0.45, dog 0.35 and sun 0.20. Apply top-k 2, then top-p 0.5. What is left?
3. In `code/main.py`, change `LOGITS = [3.0,` to `LOGITS = [5.0,`. How many words does top-p 0.9 keep now?

<details><summary>Answers</summary>

1. Two at 0.7, since 0.5 + 0.3 = 0.8. Three at 0.9, since 0.8 + 0.15 = 0.95.
2. Top-k leaves cat 0.45 / 0.8 = 0.56 and dog 0.44. Cat alone passes 0.5, so only cat is left. With one word left, nothing is left to chance, just like greedy.
3. Two. Sunny now has 0.834 and cloudy 0.068, together 0.902. A sure model gets a shorter list.

Site mission: 0.85 keeps 4 words, since 3 reach only 0.800. 0.6 keeps 2, since 0.405 + 0.246 = 0.651.

</details>
