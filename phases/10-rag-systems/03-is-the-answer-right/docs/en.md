# Is the Answer Right?

> Score the retrieval step and the answer step separately, so a bad answer points to the step to fix.

**Type:** Build   **Prerequisites:** Retrieve and Rerank   **Time:** ~15 minutes

![Cover illustration for Is the Answer Right?](../assets/cover.jpg)

*AI-generated illustration (Z-Image Turbo)*

## In Plain Words

A RAG system can fail in two places. Picture a student answering from open notes: if the right page is never opened, the answer is wrong, and if the page is open but the student adds a made-up line, the answer is still bad.

One total grade cannot say which happened, so each step gets its own score.

## Key Terms

- **Gold passage**: the passage a person marked as holding the answer to a test question.
- **Recall@k**: the share of test questions whose gold passage appears among the top k results.
- **MRR**: mean reciprocal rank. Each question scores one divided by the rank of its gold passage, and the scores are averaged.
- **Faithfulness**: the share of an answer's sentences that the retrieved passages support. It checks grounding, not truth.

## The Problem

A help bot answers from nine short policy passages. Asked five test questions, it gets three right and two wrong. Was the right passage never found, or found and ignored?

## The Concept

Scoring retrieval and answering separately tells you which step to fix.

```text
test question     rank of the right passage
return window     2
refund time       1
software          1
broken item       8
gift cards        1

recall@1: rank 1 in 3 of 5        = 0.6
recall@3: rank 1 to 3 in 4 of 5   = 0.8
MRR: (1/2 + 1 + 1 + 1/8 + 1) / 5
   = 3.625 / 5 = 0.725 (main.py shows 0.72)

faithfulness of an answer with 2 sentences,
one copied from a passage, one invented:
1 of 2 supported = 0.5
```

[![Five questions scored one by one](../assets/clip.gif)](../assets/clip.mp4)

*The right passage is green. Below: recall@1 (green), recall@3 and MRR (blue), faithfulness with an invented line (orange).*

![Score each step on its own](../assets/diagram-score-steps.gif)

*Retrieval (blue) and answering (green) have separate scores.*

![Which step failed](../assets/diagram-triage.gif)

*Passage not found (red), passage ignored (yellow), or answer made up (purple).*

![Gold passage rank and faithfulness](../assets/fig-retrieval-and-faithfulness.gif)

*Orange marks trouble: a passage at rank 8, and an invented line that halves faithfulness.*

<details><summary>The math (optional)</summary>

The broken-order question shares no word with any passage, so every passage scores zero and the order is arbitrary.

A sentence is supported when at least 0.6 of its content words appear in the top three passages. Copying the top passage scores 1.0. The invented line is "Shipping is always free."

</details>

## Build It

`rank` orders passages by shared rare words. `recall_at_k` and `mrr` turn the gold ranks into two numbers.

```python
# recall_at_k([2, 1, 1, 8, 1], 3) -> 0.8
def recall_at_k(ranks, k):
    return sum(r <= k for r in ranks) / len(ranks)

# mrr([2, 1, 1, 8, 1]) -> 0.725
def mrr(ranks):
    return sum(1 / r for r in ranks) / len(ranks)

# 1 of the 3 words is in the context, 1/3 < 0.6 -> False
def supported(sentence, context, need=0.6):
    w = words(sentence)  # shipping, always, free
    return len(w & words(context)) / len(w) >= need
```

`faithfulness` splits an answer into sentences and counts the supported ones. A faithful answer can still be wrong: for the first question the top passage is the wrong one, and copying it is faithful to it.

```bash
cd ai-engineering-in-motion
python3 -m pytest phases/10-rag-systems/03-is-the-answer-right -q
python3 phases/10-rag-systems/03-is-the-answer-right/code/main.py
```

## Use It

Ragas scores these steps with a language model as judge, so it needs no hand-labelled answers. Compare its faithfulness with ours on the same questions.

Sources: [RAGAS paper](https://arxiv.org/abs/2309.15217), [Ragas documentation](https://docs.ragas.io/).

## Ship It

`outputs/skill-rag-scorecard.md` builds a small test set and reports recall, MRR and faithfulness per step.

## Exercises

1. Four questions find their passage at ranks 1, 2, 4 and 1. Work out recall@1, recall@3 and MRR.
2. In `code/main.py`, change `shows up broken` to `shows up damaged`. What rank does the damaged-items passage get, and what is recall@3?
3. An answer has 4 sentences. One is made up, and one is copied from a wrong retrieved passage. What is its faithfulness?

<details><summary>Answers</summary>

1. Recall@1 is 2 / 4 = 0.5, recall@3 is 3 / 4 = 0.75, and MRR is (1 + 1/2 + 1/4 + 1) / 4 = 0.6875.
2. Rank 1, because question and passage now share "damaged". Recall@3 becomes 5 / 5 = 1.0.
3. 3 / 4 = 0.75. The sentence from the wrong passage still counts as supported, so faithfulness does not prove an answer right.

Site mission: rank 5, and recall@3 falls to 0.6. No word is shared, so every passage scores 0 and the list order decides. The passage is simply fifth.

</details>
