# A Knowledge Assistant

> Build a small RAG assistant that answers from your own documents, cites its source, and says "not found" when nothing fits.

**Type:** Build   **Prerequisites:** 18/01 A Chatbot   **Time:** ~15 minutes

![Cover illustration for A Knowledge Assistant](../assets/cover.jpg)

*AI-generated illustration (Z-Image Turbo)*

## In Plain Words

A knowledge assistant answers from your own papers, not from memory. Imagine a librarian who cuts every page into slips, lays the slips out, and picks the ones whose words best match your question. The answer is read from those slips with their page named. If no slip comes close, the librarian says it is not there.

## Key Terms

- **Chunk**: a short piece of a document, cut so it can be found and read on its own.
- **Embedding**: a list of numbers standing for a text, so that similar texts get similar lists.
- **Retrieval**: picking the chunks whose embeddings lie nearest the question's embedding.
- **Citation**: a tag that names the document and chunk an answer came from.
- **Recall at k**: the share of questions whose answer text appears in the top k chunks.

## The Problem

Customers ask about returns, shipping, warranty and care. The answers live in four short documents. How do you answer from them only, show where each answer came from, and refuse a question they do not cover?

## The Concept

The model may only repeat what retrieval hands it, so the quality of the chunks decides the quality of the answer.

```text
"Where is the serial number?"
chunk warranty#1   score 0.37
all other chunks   score 0.00
0.37 is over the floor of 0.15
answer: that chunk's text + [warranty#1]

"Who won the football match yesterday?"
all chunks         score 0.00
0.00 is under 0.15
answer: not found

six test questions, cut at 80 characters
answer in the top chunk   3 / 6 = 0.50
answer in the top three   5 / 6 = 0.83
cut at 200 characters
answer in the top chunk   6 / 6 = 1.00
```

[![Score bars grow for each chunk, one is picked, then a stray question finds none](../assets/clip.gif)](../assets/clip.mp4)

*Each bar scores one chunk, the best in blue. The dashed line is the floor. The football question ends with no bars.*

![Documents become chunks, vectors and a cited answer](../assets/diagram-rag-pipeline.gif)

*Documents (yellow) become chunks and vectors (purple). A search (blue) picks one for the cited answer (green).*

![A score floor decides between an answer and not found](../assets/diagram-not-found.gif)

*Above the floor: a cited answer (green). Below it: "not found" (yellow).*

![Recall for two chunk sizes](../assets/fig-recall-by-chunk-size.gif)

*Orange checks the top chunk, blue the top three. At 80 characters the top chunk misses half the answers.*

<details><summary>The math (optional)</summary>

Chunks overlap by 40 characters. Cut at 80 characters, the four documents make 30 chunks. Cut at 200 they make 9, and recall at 1 and at 3 are both 1.00.

A chunk's weight for a word is its count times `log(N / df) + 1`, where N is the number of chunks and df is how many contain the word. Vectors are then scaled to length 1, so their dot product is the cosine score.

</details>

## Build It

Cut with overlap, weight words, and rank chunks by cosine score.

```python
# chunk("abcdefghij", 5, 2) -> ["abcde", "defgh", "ghij"]
def chunk(text, size, overlap):
    step = size - overlap
    return [text[i:i + size] for i in range(0, max(len(text) - overlap, 1), step)]

# retrieve(ix, "Where is the serial number?")[0] -> (0.37, "warranty", 1, text of the chunk)
def retrieve(ix, question, k=3):
    scores = ix["mat"] @ embed(question, ix["index"], ix["idf"])  # one score per chunk
    return [(float(scores[j]), *ix["items"][j]) for j in np.argsort(-scores)[:k]]

# answer(ix, "Who won the football match yesterday?") -> "not found"
# whole_sentences drops the half sentence a cut leaves at either end
def answer(ix, question, k=3, min_score=0.15):
    score, src, i, text = retrieve(ix, question, k)[0]
    return "not found" if score < min_score else f"{whole_sentences(text, i)} [{src}#{i}]"
```

`recall_at(size, k)` counts the questions whose answer text lands in the top k chunks.

```bash
cd ai-engineering-in-motion
python3 -m pytest phases/18-real-world-ai-projects/02-a-knowledge-assistant -q
python3 phases/18-real-world-ai-projects/02-a-knowledge-assistant/code/main.py
```

## Use It

A production assistant uses a learned embedding model and a vector database. The check is the same: recall at k on questions you wrote down.

Sources: [RAG paper](https://arxiv.org/abs/2005.11401),
[Sentence Transformers quickstart](https://www.sbert.net/docs/quickstart.html).

## Ship It

`outputs/skill-rag-assistant-check.md` reviews a RAG assistant for chunking, citations, a not-found rule and a recall check.

## Exercises

1. `chunk("abcdefghij", 4, 2)` cuts 4 letters and moves on 2 each time. Write the pieces.
2. The six best scores are 0.58, 0.29, 0.48, 0.20, 0.37 and 0.25. Which questions become "not found" at `min_score` 0.3?
3. The longest document has 362 characters. Cut at 500, how many chunks are there, and what is an answer?

<details><summary>Answers</summary>

1. `abcd`, `cdef`, `efgh`, `ghij`.
2. The second, fourth and sixth: 0.29, 0.20 and 0.25 are below 0.3.
3. 4 chunks, one per document. Every answer is a whole document, so it is found but slow to read.

Site mission: recall at 1 stays at 0.5, the same as at 80 characters, while recall at 3 rises to 1.0.

</details>
