# Classify, Tag and Search

> Three everyday text jobs, one counting idea underneath.

**Type:** Build   **Prerequisites:** tokens and embeddings, attention   **Time:** ~15 minutes

![Cover illustration for Classify, Tag and Search](../assets/cover.jpg)

*AI-generated illustration (Z-Image Turbo)*

## In Plain Words

A help desk gets thousands of messages. Someone has to sort them, pick out the names and places inside, and find the old answer that fits a new question.

You can do all three by counting. Count which words go with which label, which clues go with which name, and which words are rare enough to be worth matching.

## Key Terms

- **Classification**: giving a whole text one label, such as billing or tech.
- **Entity tagging**: giving each word a tag, such as person, place or none.
- **TF-IDF**: a word weight that is high for a word frequent in one document but rare across all documents.
- **Cosine similarity**: how closely two vectors point the same way, from 0 to 1 for weights that are never negative.
- **Semantic search**: finding documents by meaning, not shared words, usually through embeddings.

## The Problem

Messages arrive faster than people can read them. A new city or customer name appears that no list has seen, and a customer asks for a refund in words your help pages never use. What is the smallest tool that handles each case?

## The Concept

Each job turns text into counts, then compares counts: a label wins, a tag wins, or a document scores highest.

```text
search 6 help pages for: refund my payment

refund is on 1 page:   weight 2.25
the is on 4 pages:     weight 1.34
my, payment: on no page, so they are skipped

the refund page says "refund" twice
its weight for refund:   2 x 2.25 = 4.50
length of its whole weight list:    7.29
score = 4.50 / 7.29 = 0.62
the other 5 pages never say "refund": 0
the refund page wins
```

[![Adding query words reorders the search results](../assets/clip.gif)](../assets/clip.mp4)

*The best match is orange, the rest blue. Adding `invoice` puts the card page on top.*

![One naive Bayes model labels texts and tags tokens](../assets/diagram-one-model.gif)

*One counting model (purple) gives a whole text a label (green) or each word a tag (orange).*

![TF-IDF weights, cosine scores, then a sorted list](../assets/diagram-tfidf-search.gif)

*Word weights (blue) become vectors (purple), and cosine scores (green) rank the pages.*

![Probability of the true label, and idf weights](../assets/fig-probability-and-idf.gif)

*Left: billing tickets are blue, tech tickets orange. Right: rare words weigh more.*

<details><summary>The math (optional)</summary>

Naive Bayes picks the label with the highest `log P(label) + Σ log P(word | label)`, adding 1 to every count so no chance is zero. "refund my card" gets billing 0.98. All 6 held-out tickets are right.

The weight is `idf = ln((1 + N) / (1 + df)) + 1`. `N` is the number of pages and `df` how many hold the word. Cosine is the dot product divided by both lengths.

</details>

## Build It

The same counting model labels texts, and tags tokens from two clues: capitalised or not, and the word before.

```python
# TRAIN holds 6 billing and 6 tech tickets
# train(TRAIN) -> label counts 6 and 6, plus word counts per label
def train(examples):
    cls, cnt = Counter(y for _, y in examples), defaultdict(Counter)
    for f, y in examples:
        cnt[y].update(f)  # "refund my card" adds 1 to each of its words
    return cls, cnt

# search("refund my payment", DOCS)[0] -> (0, 0.62): page number, score
def search(query, docs):
    w = idf(docs)  # rare words get a high weight
    return sorted(((i, cos(vec(query, w), vec(d, w))) for i, d in enumerate(docs)), key=lambda p: -p[1])
```

```bash
cd ai-engineering-in-motion
python3 -m pytest phases/07-natural-language-processing/03-classify-tag-and-search -q
python3 phases/07-natural-language-processing/03-classify-tag-and-search/code/main.py
```

## Use It

scikit-learn's `TfidfVectorizer` builds the same vectors, and spaCy ships a trained tagger. For meaning-based search, sentence-transformers embeds a query and documents so a paraphrase with no shared word still matches.

Sources: [scikit-learn text features](https://scikit-learn.org/stable/modules/feature_extraction.html),
[spaCy linguistic features](https://spacy.io/usage/linguistic-features),
[Sentence-BERT](https://arxiv.org/abs/1908.10084),
[semantic search guide](https://www.sbert.net/examples/applications/semantic-search/README.html).

## Ship It

`outputs/skill-text-task-picker.md` helps you choose between a label, a tag or a search for a new text problem.

## Exercises

1. `your` is on 2 of the 6 pages. Put `your`, `the` and `refund` in order of weight, highest first.
2. "get my money back" scores 0 on every page. Why? Change one word so that the refund page wins.
3. In `code/main.py`, change `Lena moved to Oslo` to `Omar visited Cairo`. Which tag is wrong, and why?

<details><summary>Answers</summary>

1. `refund` (1 page), `your` (2 pages), `the` (4 pages). Weights: 2.25, 1.85, 1.34.
2. No page holds any of the four words. "get my refund back" scores 0.62.
3. Cairo is tagged PER, not LOC. "visited" is new, so only the capital letter is left. In training 5 people and 5 places had one, a tie, and the first label wins.

Site mission: with `invoice` the card page (number 2) leads, 0.47 to 0.36. Without it the refund page (number 0) leads, 0.44 to 0.29.

</details>
