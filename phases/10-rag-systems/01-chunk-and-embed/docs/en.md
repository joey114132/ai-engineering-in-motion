# Chunk and Embed

> Cut a document into passages a search can match, and turn each passage into numbers.

**Type:** Build   **Prerequisites:** Python basics   **Time:** ~15 minutes

![Cover illustration for Chunk and Embed](../assets/cover.jpg)

*AI-generated illustration (Z-Image Turbo)*

## In Plain Words

RAG answers from your own files, so each file is first cut into small passages called chunks. Think of copying a textbook onto index cards, then picking the card that best matches a question.

If a card ends in the middle of a sentence, the answer is split over two cards, so neither matches well. Cutting at sentence ends keeps each answer on one card.

## Key Terms

- **Chunk**: a short passage cut from a document, small enough to compare with a question and to fit into a prompt.
- **Overlap**: the text that two neighbouring fixed-size chunks share, so a sentence near a cut may survive whole in one of them.
- **Embedding**: a list of numbers for a text, built so that texts with similar words get similar lists.
- **Cosine similarity**: a score for how closely two embeddings point the same way. Near one means similar, near zero means unrelated.

## The Problem

A PDF turns into text with line breaks inside words, and a question needs the one passage that holds its answer. Cut the text every fixed number of characters and some sentences are split. A split sentence scores lower, so the right passage can lose.

## The Concept

Search can only find what cleaning and chunking kept.

```text
question words that count:
book, member, borrow

whole-sentence chunk, 6 words:
member borrow six book three week
shared words: 3
score = 3 / (sqrt(3) x sqrt(6)) = 0.71

fixed-size chunk, cut after "Members":
borrow six book three week
late book cost ten cent day
"member" is lost, "book" is there twice
shared: borrow 1 + book 2 = 3
size: nine words once, book twice
9 x 1 + 2 x 2 = 13
score = 3 / (sqrt(3) x sqrt(13)) = 0.48
```

[![Two ways of cutting one text, then the score bars](../assets/clip.gif)](../assets/clip.mp4)

*Orange: fixed-size chunks cut two sentences. Green: whole-sentence chunks cut none and score higher.*

![From a raw file to vectors](../assets/diagram-file-to-vectors.gif)

*A raw file (gray) becomes clean text (blue), chunks (yellow) and vectors (green).*

![Fixed size against whole sentences](../assets/diagram-two-cuts.gif)

*Same text, 4 chunks each: 2 sentences cut (red) against none (green).*

![Score of every chunk against the question](../assets/fig-chunk-scores.gif)

*The best chunk is green: 0.48 at fixed size, 0.71 with whole sentences.*

<details><summary>The math (optional)</summary>

Each word is hashed with `crc32` into one of 64 slots and adds 1 there. Dividing by the vector's length, `sqrt(sum of squares)`, makes it a unit vector, so the dot product of two vectors is their cosine similarity.

</details>

## Build It

`clean` re-joins line-split words, losing real hyphens. `fixed_chunks` ignores where sentences end. `sentence_chunks` packs whole sentences until the next one would not fit.

```python
def clean(text):
    return re.sub(r"\s*\n\s*", " ", re.sub(r"-\n(\w)", r"\1", text)).strip()

# 229 characters, size 75, overlap 15
# -> 0-75, 60-135, 120-195, 180-229
def fixed_chunks(text, size, overlap):
    out, i = [], 0
    while True:
        j = min(i + size, len(text))
        out.append((i, j))
        if j == len(text):
            return out
        i += size - overlap  # 75 - 15 = 60 further each time
```

`embed` hashes each word into a slot and scales the vector to length one. `cosine` is then a plain dot product.

```python
# embed("late books") -> 0.71 in two of the 64 slots, 0 elsewhere
def embed(text, dim=64):
    v = [0.0] * dim
    for w in re.findall(r"[a-z]+", text.lower()):
        if w not in STOP:  # skip words like "the" and "how"
            v[zlib.crc32(w.rstrip("s").encode()) % dim] += 1
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]  # scaled to length 1
```

```bash
cd ai-engineering-in-motion
python3 -m pytest phases/10-rag-systems/01-chunk-and-embed -q
python3 phases/10-rag-systems/01-chunk-and-embed/code/main.py
```

## Use It

A real embedding model understands meaning, not only shared words: `SentenceTransformer(...).encode(texts, normalize_embeddings=True)`. Compare its scores with `embed`, and try pypdf for the loading step.

Sources: [pypdf](https://pypdf.readthedocs.io/en/stable/), [Sentence Transformers](https://www.sbert.net/), [MTEB](https://arxiv.org/abs/2210.07316).

## Ship It

`outputs/skill-chunk-check.md` inspects a chunker's cut points and counts the sentences it splits.

## Exercises

1. A text has 100 characters. Cut it with size 40 and overlap 10. Where does each chunk start and end?
2. In `code/main.py`, change the question `how many books can a member borrow` to `what do late books cost`. Which cut wins now, and why?
3. Why do "dog bites man" and "man bites dog" get the same vector from `embed`?

<details><summary>Answers</summary>

1. 0 to 40, 30 to 70 and 60 to 100. Each start is 40 - 10 = 30 further.
2. The fixed-size cut, 0.52 to 0.48. This time both best chunks hold the whole answer sentence, and the fixed one says "books" twice, which lifts its score.
3. Each word only adds 1 to its own slot. Both texts have the same three words, so order leaves no trace.

Site mission: at 30, still 2 sentences are cut, in 5 chunks. At 60 none is cut, because even the longest sentence fits inside the overlap, but there are 12 chunks to store and search.

</details>
