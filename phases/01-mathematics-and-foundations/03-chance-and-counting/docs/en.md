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

*The estimate (blue) wobbles, then settles near the exact value (dashed).*

![Two dice counted to get one sixth](../assets/diagram-two-counts.gif)

*Two counts (purple), then divide (green).*

```text
two dice: 6 x 6 = 36 ways
sum 7: 1+6 2+5 3+4 4+3 5+2 6+1
chance: 6 / 36 = 1/6
```

Count the filter's flagged pile the same way.

```text
10,000 emails
spam  2%:   200, 99% flagged: 198
good 98%: 9,800,  5% flagged: 490

flagged pile: 198 + 490 = 688
spam in it: 198 / 688 = 0.288
```

![Ten thousand emails split into flagged piles](../assets/diagram-flagged-pile.gif)

*Good mail (red) far outnumbers spam (green): only about 29% of the pile is spam.*

A pickier filter flags only 0.5% of good mail, 49 emails. The share rises to 198 / 247, about 0.80.

![Flagged spam share against the base rate for two filters](../assets/fig-flagged-share.gif)

*Rarer spam makes a flag less trustworthy. The pickier filter (blue) beats the first (orange).*

Combinations have a shortcut. To choose 2 of 5 friends, pick 5 ways, then 4. That counts each pair twice, as AB and BA.

```text
5 x 4 / (2 x 1) = 10 pairs
```

<details><summary>The math (optional)</summary>

`P(spam | flagged)` is read "the chance of spam, given flagged". It equals `0.02 × 0.99 / (0.02 × 0.99 + 0.98 × 0.05) = 0.2878`. This is Bayes' rule.

Choosing k of n things gives `n! / (k! (n - k)!)` ways, where `5!` means 5 x 4 x 3 x 2 x 1.

</details>

## Build It

```python
def bayes(prior, tpr, fpr):
    check(prior, tpr, fpr)  # stops unless all three are between 0 and 1
    # prior: share of mail that is spam (the base rate)
    # tpr: share of spam that is flagged; fpr: share of good mail that is flagged
    return prior * tpr / (prior * tpr + (1 - prior) * fpr)

bayes(0.02, 0.99, 0.05)  # 0.2878, the same as 198 / 688
comb(5, 2)  # 10; main.py prints it as choose
count_outcomes(2, lambda r: sum(r) == 7)  # (36, 6): all rolls r, and those that sum to 7
```

`simulate` makes the random emails, the same ones each run.

```bash
cd ai-engineering-roadmap-guide
python3 -m pytest phases/01-mathematics-and-foundations/03-chance-and-counting -q
python3 phases/01-mathematics-and-foundations/03-chance-and-counting/code/main.py
```

## Use It

Python already has `math.comb` and `random`.

Sources: [Dive into Deep Learning, probability](https://d2l.ai/chapter_preliminaries/probability.html),
[Mathematics for Computer Science](https://courses.csail.mit.edu/6.042/spring18/mcs.pdf).

## Ship It

`outputs/skill-base-rate-check.md` checks whether a claim about a test or alert accounts for how rare the event is.

## Exercises

1. By hand, suppose 10% of the 10,000 emails are spam. What share of flagged mail is spam?
2. By hand, what is the chance that two dice sum to 10?
3. Add `print(count_outcomes(3, lambda r: sum(r) == 10))` at the bottom of `code/main.py`. What do the two numbers mean?

<details><summary>Answers</summary>

1. 990 spam and 450 good are flagged. 990 / 1,440 is about 0.69.
2. 4+6, 5+5 and 6+4 are 3 ways of 36, so 1/12.
3. (216, 27): three dice land in 216 ways, and 27 sum to 10.

Site mission: more likely. Of 10,000 emails, 4,950 spam and 250 good are flagged, a share of about 0.95.

</details>
