# Attention

> Let every word look at every other word and decide what matters.

**Type:** Build   **Prerequisites:** tokens and embeddings, memory in sequences   **Time:** ~15 minutes

![Cover illustration for Attention](../assets/cover.jpg)

*AI-generated illustration (Z-Image Turbo)*

## In Plain Words

Imagine reading a sentence and, for each word, glancing back at the words that help explain it. You do not treat them equally. Some get a long look and some barely a glance.

Attention does exactly that with numbers. Each word asks a question, scores every word as an answer, and takes a blend that leans toward the best matches.

## Key Terms

- **Query**: a vector describing what one token is looking for.
- **Key**: a vector describing what a token offers, matched against queries.
- **Value**: the content a token hands over when it is chosen.
- **Attention**: a blend of values, weighted by how well each key matches the query.
- **Transformer**: a stack of blocks, each with attention and a small feed-forward layer.

## The Problem

A recurrent network passes memory one step at a time, so far-away words fade. Reading a long sentence, how can a word reach the one that explains it directly, however far away it is?

## The Concept

Attention scores every key against the query, turns the scores into weights that sum to 1, and returns the weighted mix of the values.

```text
query points at cat, scale 3
score = 3 x cosine of the angle to the word

cat:   3 x 1.00 = 3.00   e^3.00 = 20.1
dog:   3 x 0.82 = 2.46   e^2.46 = 11.7
bird:  3 x 0.34 = 1.02   e^1.02 = 2.8
mat, sofa, bed together:          0.5
sum: 20.1 + 11.7 + 2.8 + 0.5 = 35.1

weights (they add up to 1)
cat:   20.1 / 35.1 = 0.57
dog:   11.7 / 35.1 = 0.33
bird:   2.8 / 35.1 = 0.08
answer: 0.57 of cat's value, 0.33 of dog's ...
```

[![A query turns around a ring and the weights follow](../assets/clip.gif)](../assets/clip.mp4)

*Blue dots are words, the black arrow the query. Thicker orange lines and longer bars mean more weight.*

![Score, softmax, then mix](../assets/diagram-attention-steps.gif)

*Score (blue), softmax (purple) and mix (green) run once per query.*

![A transformer block adds attention and a feed-forward layer](../assets/diagram-transformer-block.gif)

*Attention (purple) and the feed-forward layer (orange) each add their result back to their input.*

![Weights at three scales, and score variance against size](../assets/fig-scale-and-variance.gif)

*Left: scale 1 (blue), 3 (orange), 20 (green). Right: raw scores (orange) spread as vectors grow, divided ones (blue) stay.*

<details><summary>The math (optional)</summary>

`attention(Q, K, V) = softmax(Q Kᵀ / √d) V`. Row by row, `Q Kᵀ` holds every score, and `d` is the vector size.

For random vectors of size 64 the raw score has variance near 64, and dividing by √64 = 8 brings it back to about 1. A causal mask gives future positions a score of -1e9, so their weight is 0.

</details>

## Build It

Score, mask, softmax, mix. A block adds attention and a feed-forward layer, each back onto its input.

```python
# attention(query(0)[None], K, K, scale=3.0)[1]
# -> cat 0.57, dog 0.33, bird 0.08, the rest near 0
def attention(Q, K, V, scale=None, mask=None):
    s = (1 / np.sqrt(Q.shape[-1]) if scale is None else scale) * Q @ K.T
    if mask is not None:
        s = np.where(mask, s, -1e9)  # a hidden word ends up with weight 0
    w = softmax(s)                   # each row adds up to 1
    return w @ V, w                  # the mix, and the weights

# x: 4 words of 8 numbers -> 4 new rows of 8 numbers
def block(x, P):
    a, _ = attention(x @ P["Wq"], x @ P["Wk"], x @ P["Wv"], mask=causal_mask(len(x)))
    x = x + a @ P["Wo"]
    return x + np.maximum(x @ P["W1"], 0) @ P["W2"]
```

```bash
cd ai-engineering-in-motion
python3 -m pytest phases/07-natural-language-processing/02-attention -q
python3 phases/07-natural-language-processing/02-attention/code/main.py
```

## Use It

PyTorch ships `torch.nn.MultiheadAttention`, which runs several attention heads side by side. Feed it random tensors and compare its output shape with `block`.

Sources: [Attention Is All You Need](https://arxiv.org/abs/1706.03762),
[Bahdanau attention](https://arxiv.org/abs/1409.0473),
[PyTorch MultiheadAttention](https://pytorch.org/docs/stable/generated/torch.nn.MultiheadAttention.html).

## Ship It

`outputs/skill-attention-debug.md` guides you through checking weights, masks and positions when a transformer misbehaves.

## Exercises

1. For three words, e to the score is 30, 15 and 5. What are the weights?
2. With a causal mask, which words can the second of four words look at? What goes wrong in training if `block` has no mask?
3. Make `x = np.random.rand(4, 8)` and `P = init_block(8)`, and reverse the rows with `x[::-1]`. Why do the rows of `attention(x, x, x)` only change places, while `block(x, P)` gives new numbers?

<details><summary>Answers</summary>

1. The sum is 50, so 0.6, 0.3 and 0.1.
2. The first and the second. Without a mask each word sees the next one, which it must predict.
3. `attention` has no sense of order, so each row meets the same rows as before. In `block` the mask lets a row see only the rows above it, and those are now different. Add this at the end of `main.py` to check:

   ```python
   x, P = np.random.rand(4, 8), init_block(8)
   y = x[::-1]
   a, b = attention(x, x, x)[0], attention(y, y, y)[0]
   print(np.allclose(a[::-1], b))  # True
   c, d = block(x, P), block(y, P)
   print(np.allclose(c[::-1], d))  # False
   ```

Site mission: at scale 20 cat gets 0.97 and dog 0.03. At scale 0 every score is 0, so all six words get 0.17.

</details>
