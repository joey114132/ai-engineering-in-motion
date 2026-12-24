# Chance and Counting

> Turn a question about chance into two counts, and see why a good test can still be wrong.

**Type:** Build   **Prerequisites:** high-school algebra, a little Python   **Time:** ~15 minutes

![Cover illustration for Chance and Counting](../assets/cover.jpg)

*AI-generated illustration (Z-Image Turbo)*

## In Plain Words

A probability is a count of the cases you want divided by a count of all the cases. A spam filter catches nearly all spam, so a flagged email looks like surely spam.

But most mail is good, and the filter flags a few good emails too. The flagged pile holds a few caught spam and many good ones. To judge one flagged email, count that pile.

## Key Terms

- **Probability**: how likely something is, from 0 (never) to 1 (always).
- **Outcome**: one way a trial can end, such as one roll of two dice.
- **Combination**: a way to choose k things out of n when order does not matter.
- **Base rate**: how common something is before any test, such as the share of mail that is spam.
- **Conditional probability**: the chance of one thing once you know another happened, such as spam given flagged.

## The Problem

A filter flags 99% of spam and 5% of good mail, and 2% of mail is spam. An email is flagged. How likely is it to be spam?

## The Concept

Many AI systems score or flag things, so you must know what a flag means when the thing is rare.

[![Running estimate of spam share among flagged mail settling](../assets/clip.gif)](../assets/clip.mp4)

*Random emails make the estimate wobble, then settle near the exact value.*

![Two dice counted to get one sixth](../assets/diagram-two-counts.gif)

*Count the ways, count all outcomes, then divide.*

![Ten thousand emails split into flagged piles](../assets/diagram-flagged-pile.gif)

*Good mail is far more common, so only about 29% of flagged mail is spam.*

![Flagged spam share against the base rate for two filters](../assets/fig-flagged-share.gif)

*Rarer spam makes a flag less trustworthy; a pickier filter, more trustworthy.*

<details><summary>The math (optional)</summary>

Probability is `favorable / total`. Two dice have 36 outcomes and 6 sum to 7, so the chance is 1/6. Choosing k of n gives `comb(n, k) = n! / (k! (n - k)!)`, so `comb(5, 2) = 10` and `comb(10, 3) = 120`.

For 10,000 emails, 200 are spam and 198 of them are flagged. Of 9,800 good emails, 490 are flagged. So the flagged pile is 198 + 490 = 688 and the spam share is 198 / 688 = 0.2878. As a formula, `P(spam | flagged) = 0.02 × 0.99 / (0.02 × 0.99 + 0.98 × 0.05)`. If the filter flags only 0.5% of good mail, the share rises to 0.8016.

</details>

## Build It

`comb(n, k)` (the picture calls it `choose`) counts the ways to pick k of n.

```python
count_outcomes(2, lambda r: sum(r) == 7)  # (36, 6): 36 rolls of two dice, 6 sum to 7
comb(5, 2)  # (5 * 4) / (2 * 1) = 10
```

```python
# 10,000 emails: 200 spam (2%) and 9,800 good
# flagged: 99% of 200 = 198 spam, 5% of 9,800 = 490 good
198 / (198 + 490)  # 198 / 688 = 0.2878, about 29% spam
198 / (198 + 49)   # only 0.5% of good mail flagged (49): about 0.80
```

`counts` splits n emails into four piles, and `bayes` gives the same share from probabilities.

```python
# prior: share of mail that is spam (base rate); tpr: share of spam flagged; fpr: share of good mail flagged
def bayes(prior, tpr, fpr):
    return prior * tpr / (prior * tpr + (1 - prior) * fpr)

def simulate(n, prior, tpr, fpr, seed=0):  # share of spam among flagged mail so far
    ...  # in main.py: draw each email, count the flagged ones, store the spam share

# the line in main.py that the mission changes: the first number in bayes is the base rate
print(counts(10_000, 0.02, 0.99, 0.05), "exact", round(bayes(0.02, 0.99, 0.05), 4))
```

`simulate` makes random emails one by one, the same ones each run. A test checks it ends within 0.03 of `bayes`.

```bash
cd ai-engineering-roadmap-guide
python3 -m pytest phases/01-mathematics-and-foundations/03-chance-and-counting -q
python3 phases/01-mathematics-and-foundations/03-chance-and-counting/code/main.py
```

## Use It

The standard library has `math.comb` and `random`; NumPy samples whole arrays. Compare `comb` with `math.comb`.

Sources: [Dive into Deep Learning, probability](https://d2l.ai/chapter_preliminaries/probability.html),
[Mathematics for Computer Science](https://courses.csail.mit.edu/6.042/spring18/mcs.pdf).

## Ship It

`outputs/skill-base-rate-check.md` checks whether a claim about a test or alert accounts for how rare the event is.

## Exercises

1. Compute `bayes(0.5, 0.99, 0.05)` before running it. Is a flagged email now more or less likely to be spam than before?
2. Use `count_outcomes(3, ...)` to count the rolls of three dice that sum to 10.
3. Change `fpr` to 0.005 in `simulate` and compare its last value with `bayes`.
