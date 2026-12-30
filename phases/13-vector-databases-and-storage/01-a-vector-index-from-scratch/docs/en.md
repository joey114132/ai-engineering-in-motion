# A Vector Index From Scratch

> Search millions of points by looking in only a few places, and measure what that costs.

**Type:** Build   **Prerequisites:** Vectors and Matrices   **Time:** ~15 minutes

![Cover illustration for A Vector Index From Scratch](../assets/cover.jpg)

*AI-generated illustration (Z-Image Turbo)*

## In Plain Words

Finding a book by walking every shelf is slow. A library sorts books into sections, and you walk only to the ones nearest your topic.

A book shelved just across a section border is missed unless you also open the next section. More sections find more of the right books but cost more walking.

## Key Terms

- **Vector**: a list of numbers that places an item, such as a sentence, as a point in space.
- **Nearest neighbour**: one of the stored points closest to the query point.
- **Index**: extra structure built ahead of time so a search can skip most points.
- **Inverted list**: one group of nearby points inside an index, named by its centre.
- **Recall**: the share of the true nearest neighbours that a search actually finds.
- **Probe count**: how many lists a search opens. More lists find more neighbours but cost more work.

## The Problem

A shop has hundreds of product vectors and a customer query. Comparing with every vector works, but slows down as products are added. How can a search skip most vectors and still find the right ones?

## The Concept

Real AI products search millions of vectors, so they accept a small loss of recall for far less work.

```text
600 points in 12 lists, averages of 60 queries
work = 12 centres + points in the opened lists

lists opened   distance checks   recall
1              12 +  44 =  56    0.88
2              12 +  95 = 107    0.99
3              12 + 148 = 160    1.00
all 12         12 + 600 = 612    1.00
brute force               600    1.00

3 lists: 160 / 600 = 27% of the work

recall 0.88: about 4.4 of the 5 true
neighbours are found
```

[![A query probing one, two, then three lists and finding its neighbours](../assets/clip.gif)](../assets/clip.mp4)

*The star is the query, orange dots are found, and black rings are the true neighbours.*

![Points are grouped into lists by their nearest centre](../assets/diagram-build.gif)

*Points (blue) get 12 centres (purple), and each point joins one list (green).*

![A query ranks the centres and scans only the nearest lists](../assets/diagram-search.gif)

*A query (blue) ranks the centres (purple) and scans only the nearest lists (yellow).*

![Recall and distance checks against lists probed](../assets/fig-recall-and-work.gif)

*Left: recall (blue) reaches 1 at three lists. Right: work (orange) grows with every list.*

<details><summary>The math (optional)</summary>

Brute force costs N distance checks per query. With L lists and p probes, the index costs about `L + p × N / L`. For N = 600 and L = 12, one probe is about 12 + 50 = 62. The measured 56 is lower, because the opened lists held 44 points on average, not 50.

</details>

## Build It

Brute force sorts every point by distance. The index sorts only the points in the probed lists.

```python
# brute([(0, 0), (3, 0), (1, 1)], (0, 0), 2) -> [0, 2]
def brute(points, q, k):
    return sorted(range(len(points)), key=lambda i: d2(points[i], q))[:k]

# returns the ids found, the distance checks, and the lists opened
def search(index, points, q, k, nprobe):
    centres, lists = index
    probed = sorted(range(len(centres)), key=lambda j: d2(q, centres[j]))[:nprobe]
    cand = [i for j in probed for i in lists[j]]  # only these points are compared
    return sorted(cand, key=lambda i: d2(points[i], q))[:k], len(centres) + len(cand), probed
```

`build` picks the centres with a few rounds of k-means, then files each point under its nearest centre.

```bash
cd ai-engineering-in-motion
python3 -m pytest phases/13-vector-databases-and-storage/01-a-vector-index-from-scratch -q
python3 phases/13-vector-databases-and-storage/01-a-vector-index-from-scratch/code/main.py
```

## Use It

Chroma runs inside your Python process or as a small server. Qdrant is a vector search engine written in Rust. Milvus offers several index types and can scale across machines.

Sources: [Chroma docs](https://docs.trychroma.com/),
[Qdrant concepts](https://qdrant.tech/documentation/concepts/),
[Milvus documentation](https://milvus.io/docs).

## Ship It

`outputs/skill-tune-vector-search.md` measures recall against brute force and raises the probe count until it meets a target.

## Exercises

1. An index holds 1,000 points in 20 equal lists. How many distance checks does opening 3 lists cost?
2. The true neighbours are 4, 7, 9, 12 and 30. A search returns 4, 7, 12, 18 and 21. What is its recall?
3. In `code/main.py`, change `600, 12, 5` to `600, 1, 5`. What does the search become?

<details><summary>Answers</summary>

1. 20 centres + 3 x 50 points = 170, instead of 1,000.
2. 3 / 5 = 0.6. It found 4, 7 and 12.
3. Brute force. The single list holds every point, so recall is 1.00 and the work is 1 + 600 = 601.

Site mission: recall rises to 0.93, because one list now holds about twice as many points. The price is 110 checks instead of 56.

</details>
