# Filters, Storage and Choice

> Keep a search honest when it has rules, and keep the vectors affordable to store.

**Type:** Build   **Prerequisites:** A Vector Index From Scratch   **Time:** ~15 minutes

![Cover illustration for Filters, Storage and Choice](../assets/cover.jpg)

*AI-generated illustration (Z-Image Turbo)*

## In Plain Words

You ask a shop assistant for the five shirts nearest your taste, but only in one size. If the assistant grabs the five nearest shirts first and then removes the wrong sizes, you may hold one shirt or none.

If the assistant sets aside the right size first, you hold five whenever five exist. Order decides whether the results run out.

## Key Terms

- **Metadata filter**: a rule on an item's labels, such as size or date, that every result must pass.
- **Selectivity**: the share of items that pass a filter. A small share means a strict filter.
- **Post-filter**: search first, then drop the results that fail the rule.
- **Pre-filter**: apply the rule first, then search only the items that pass it.
- **Quantization**: storing each number with fewer bits to save memory, at the cost of small rounding errors.

## The Problem

A shop search must return the five nearest products, but only products in stock. Sometimes the page shows two items or none. Why does the same search work for some filters and fail for others?

## The Concept

Real AI products search with filters such as customer, date or language, and the order decides whether results run out.

```text
want the 5 nearest products in stock
600 products, 1 in 4 is in stock

search first, filter after
5 nearest, each in stock with chance 0.25
5 x 0.25 = 1.25 left on average
(1.32 when measured over 60 queries)

filter first, search after
600 x 0.25 = 150 products in stock
5 nearest of those 150 = 5 results

memory for 1,000,000 vectors of 768 numbers
float32, 4 bytes each: 3,072,000,000 bytes
int8, 1 byte each:       768,000,000 bytes
```

[![A filter tightening from all points to two percent, with results vanishing for the post-filter](../assets/clip.gif)](../assets/clip.mp4)

*Black dots pass the filter. Orange rings are the five nearest of all, and blue squares the five nearest that pass.*

![Two orders of filter and search](../assets/diagram-order.gif)

*Order decides: 1.3 left (red) or 5 of 5 (green).*

![A choice between PostgreSQL, a managed service and an engine](../assets/diagram-choice.gif)

*PostgreSQL (green), a managed service (blue), or an engine with hybrid search (purple).*

![Results returned against filter share, and memory for float32 against int8](../assets/fig-filters-and-memory.gif)

*Left: filtering after (orange) or before (blue). Right: float32 (orange) or int8 (blue).*

<details><summary>The math (optional)</summary>

If a filter keeps a share `s` of points at random, post-filtering returns about `k × s` of the k nearest. Pre-filtering returns k whenever at least k points pass.

Memory is `n × dim × bytes per number`. int8 maps the largest number to 127, so rounding is at most half a step. Recall slips from 1.00 to 0.975 on the lesson's 16-number vectors.

</details>

## Build It

Both filters use the same nearest search. Only the order differs.

```python
# with s = 0.25: about 1.3 of 5 results left
def post_filter(points, tags, q, k, s):
    return [i for i in nearest(points, q, k) if tags[i] < s]

# with s = 0.25: always 5 results here
def pre_filter(points, tags, q, k, s):
    return nearest(points, q, k, [i for i in range(len(points)) if tags[i] < s])
```

`to_int8` scales the biggest number to 127 and rounds every number to a whole step.

```python
# to_int8([[1.27, -0.5], [0.3, 0.0]]) -> [[127, -50], [30, 0]], step 0.01
def to_int8(vecs):
    scale = max(abs(x) for v in vecs for x in v) / 127
    return [[round(x / scale) for x in v] for v in vecs], scale
```

```bash
cd ai-engineering-in-motion
python3 -m pytest phases/13-vector-databases-and-storage/02-filters-storage-and-choice -q
python3 phases/13-vector-databases-and-storage/02-filters-storage-and-choice/code/main.py
```

## Use It

Qdrant runs payload filters during the search, not after it. Pinecone is a managed database that stores metadata with each vector. Weaviate adds hybrid search, which mixes keyword and vector scores. pgvector adds a vector column to PostgreSQL, so SQL filters apply.

Sources: [Qdrant concepts](https://qdrant.tech/documentation/concepts/),
[Pinecone overview](https://docs.pinecone.io/guides/get-started/overview),
[Weaviate documentation](https://docs.weaviate.io/weaviate),
[pgvector README](https://github.com/pgvector/pgvector).

## Ship It

`outputs/skill-choose-a-vector-store.md` checks filter order, memory size and where the vectors should live.

## Exercises

1. A filter keeps 40% of the points. About how many of the 10 nearest pass?
2. In `code/main.py`, change `0.1, 0.02)` to `0.1, 0.005)`. Only 3 of 600 points pass. What does `pre_filter` return for 5?
3. How much memory do 10,000,000 vectors of 384 numbers take as float32, and as int8?

<details><summary>Answers</summary>

1. 10 x 0.4 = 4. To expect 10, fetch 10 / 0.4 = 25.
2. It returns 3, on the line labelled 0% after rounding. It promises 5 only when at least 5 points pass.
3. 10,000,000 x 384 x 4 = 15,360,000,000 bytes, about 15.4 GB. As int8 it is a quarter, about 3.8 GB.

Site mission: about 5 on average (4.93), since 20 x 0.25 = 5. But that is only an average: single queries return between 2 and 10.

</details>
