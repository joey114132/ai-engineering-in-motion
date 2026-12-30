# Retrieve and Rerank

> Search by meaning and by exact words, merge the lists, then let a careful reader pick the best passage.

**Type:** Build   **Prerequisites:** Chunk and Embed   **Time:** ~15 minutes

![Cover illustration for Retrieve and Rerank](../assets/cover.jpg)

*AI-generated illustration (Z-Image Turbo)*

## In Plain Words

Searching a library has two tools. A librarian who knows topics hands you books on the same idea, but an unfamiliar part number means nothing to them. A card index matches the exact number, yet misses books that use other words.

Asking both and merging the answers keeps the right book near the top. A final reader who sees your question beside each book then picks the best one.

## Key Terms

- **Vector search**: finding the stored vectors closest to a query vector. Exact search scores every one; approximate indexes skip most of them.
- **BM25**: a keyword score that rewards rare words found in a passage and trims the bonus for long passages.
- **Rank fusion**: merging ranked lists. Each document earns one over (sixty plus its rank) from every list it appears in.
- **Reranker**: a second model that reads the question and one passage together and scores the pair. It runs on the top few results only.

## The Problem

Someone asks what error E1234 means. A meaning search ranks the page for a different error first, because it cannot read the code. A keyword search finds the right page, but it would miss a question phrased in synonyms.

## The Concept

Questions mix ideas and exact names, so a retriever should use both and recheck the best few.

```text
question: what does E1234 mean
meaning list:   1. doc 3   2. doc 0
keyword list:   1. doc 0   2. doc 3

fusion adds 1 / (60 + rank) from both lists
doc 3:  1/61 + 1/62 = 0.0164 + 0.0161 = 0.0325
doc 0:  1/62 + 1/61 = 0.0161 + 0.0164 = 0.0325
a tie, and doc 3 was met first

reranker: share of question words found
doc 0 has "E1234" and "mean":  2 of 2 = 1.0
doc 3 has only "mean":         1 of 2 = 0.5
doc 0 moves to the top
```

[![Seven passages change places across four steps](../assets/clip.gif)](../assets/clip.mp4)

*Green is doc 0, the right one. Orange is doc 3, a different code.*

![One question through the pipeline](../assets/diagram-hybrid-pipeline.gif)

*Meaning (blue) and keyword (purple) searches feed fusion (yellow), then the reranker (green).*

![Each search covers the other's gap](../assets/diagram-search-gaps.gif)

*Meaning search (blue) misses the code. Keyword search (purple) finds it.*

![Rank of three documents at each step](../assets/fig-rank-by-step.gif)

*Doc 0 (green) against doc 3 (orange).*

<details><summary>The math (optional)</summary>

BM25 adds, for each query word, `idf × tf × (k1 + 1) / (tf + k1 × (1 - b + b × length / average))`, with k1 = 1.5 and b = 0.75. `tf` counts the word in the passage, and `idf` is high for a rare word.

</details>

## Build It

`dense_rank` scores every stored vector and sorts. `bm25_rank` does the same with word counts. `rrf` merges them, and `rerank` re-sorts the top few by `coverage`.

```python
# rrf([[3, 0], [0, 3], [0, 3]]) -> [0, 3]
def rrf(rankings, k=60):
    score = {}
    for r in rankings:
        for pos, i in enumerate(r, 1):  # 1st place gives 1/61
            score[i] = score.get(i, 0) + 1 / (k + pos)
    return sorted(score, key=lambda i: -score[i])

# coverage("what does E1234 mean", DOCS[3]) -> 0.5
def coverage(query, doc):
    q = set(words(query))
    return len(q & set(words(doc))) / len(q)
```

The meaning vector ignores codes like E1234 on purpose, and the keyword list repairs that.

```bash
cd ai-engineering-in-motion
python3 -m pytest phases/10-rag-systems/02-retrieve-and-rerank -q
python3 phases/10-rag-systems/02-retrieve-and-rerank/code/main.py
```

## Use It

A real reranker is a cross-encoder model, for example from Sentence Transformers. It replaces `coverage`.

Sources: [cross-encoders](https://www.sbert.net/examples/applications/cross-encoder/README.html), [rank fusion paper](https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf), [Passage Re-ranking with BERT](https://arxiv.org/abs/1901.04085).

## Ship It

`outputs/skill-hybrid-search-check.md` tests a retriever on exact codes and on paraphrases, then checks the fused and reranked order.

## Exercises

1. Doc A is 1st in one list and 4th in the other. Doc B is 2nd in both. Which one wins the fusion?
2. In `code/main.py`, change `rrf([d, s])` to `rrf([d, s, s])`. Which doc leads the fused list?
3. A long manual has "E1234" on page 1 and an unrelated "mean" on page 9. What does `coverage` give it?

<details><summary>Answers</summary>

1. B. It earns 1/62 + 1/62 = 0.0323, and A earns 1/61 + 1/64 = 0.0320. Two good places beat one top place.
2. Doc 0. It is now 1st in two of the three lists.
3. 1.0, a full score, because both words are there. It only counts words. A real reranker reads whether they belong together.

Site mission: all four lists start 0, 1, 2, 6. The question has no code, so both searches see the same two words and rank alike.

</details>
