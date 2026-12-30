# Tokens and Embeddings

> Turn text into pieces and numbers, and see why similar words end up close together.

**Type:** Build   **Prerequisites:** vectors and matrices, a neural network from scratch   **Time:** ~15 minutes

![Cover illustration for Tokens and Embeddings](../assets/cover.jpg)

*AI-generated illustration (Z-Image Turbo)*

## In Plain Words

A model reads numbers, not letters. A tokenizer cuts text into pieces, the way you spot familiar chunks inside a long word, and gives each piece a number.

Each piece then gets a short list of numbers. Words used in similar sentences get similar lists, because the lists are built from which words appear near each other.

## Key Terms

- **Token**: one piece of text the model sees, such as a word, a word part or a single character.
- **Vocabulary**: the full list of tokens a model knows, each with its own number.
- **BPE**: byte-pair encoding. It builds tokens by repeatedly gluing the most common neighbouring pair.
- **Embedding**: a short list of numbers standing for a token, placed so similar tokens sit near each other.
- **Cosine similarity**: how closely two vectors point the same way, from -1 to 1.

## The Problem

A model cannot take a raw word, and no list holds every word. A word such as "walker" may never appear in training. How can text become numbers that keep its meaning, even for new words?

## The Concept

Every language model starts here: tokens decide what the model sees, and embeddings decide what it treats as alike.

```text
toy corpus: walking 6 times, talking 5,
walked 4, talked 4, talks 3, walks 2

pair a + l is in every word:
6 + 5 + 4 + 4 + 3 + 2 = 24, the top count
pair e + d is in walked and talked: 4 + 4 = 8

150 letters at the start
1. glue a + l:    150 - 24 = 126 tokens
2. glue al + k:   126 - 24 = 102
3. glue w + alk:  102 - 12 = 90
4 to 7: t + alk, i + n, in + g, e + d
after 7 merges:   48 tokens

walking = walk | ing
walker, never seen = walk | e | r
```

[![Letters merge step by step into word pieces](../assets/clip.gif)](../assets/clip.mp4)

*Orange names the most common pair, and green marks the token it becomes. The count falls from 150 to 48.*

![Text is split into tokens, then looked up as vectors](../assets/diagram-text-to-vectors.gif)

*Text (blue) splits into tokens (purple), and each token gets a vector (green).*

![BPE counts pairs, glues one, and repeats](../assets/diagram-bpe-loop.gif)

*Count pairs (blue), glue the top one (purple), and keep the new token (green).*

![Token count against merges, and a map of word vectors](../assets/fig-merges-and-map.gif)

*Right: animals (blue) and foods (orange) land in separate groups.*

<details><summary>The math (optional)</summary>

For embeddings, count which words appear within 2 words of each other. Keep `max(log(p(w,c) / (p(w) p(c))), 0)`, which is high when two words meet more often than by chance. An SVD then squeezes each row to 2 numbers. Cosine between `cat` and `dog` is above 0.9, and between `cat` and `apple` below 0.2.

</details>

## Build It

Glue the top pair, repeat, then replay the glue order on any word.

```python
# learn_bpe(WORDS, 3) -> (a, l), (al, k), (w, alk)
def learn_bpe(words, n):
    words, merges = {tuple(w): f for w, f in words.items()}, []
    for _ in range(n):
        counts = pair_counts(words)                 # first round: (a, l) 24, (l, k) 24
        merges.append(max(counts, key=counts.get))  # the first top pair wins
        words = {merge(w, merges[-1]): f for w, f in words.items()}
    return merges

# encode("walker", the 7 merges) -> walk, e, r
def encode(word, merges):
    w = tuple(word)
    for pair in merges:
        w = merge(w, pair)
    return w
```

```bash
cd ai-engineering-in-motion
python3 -m pytest phases/07-natural-language-processing/01-tokens-and-embeddings -q
python3 phases/07-natural-language-processing/01-tokens-and-embeddings/code/main.py
```

## Use It

The Hugging Face `tokenizers` library trains BPE at scale. Train it on `WORDS` and compare how it splits `walker`.

Sources: [Hugging Face tokenizers](https://huggingface.co/docs/tokenizers/index),
[BPE for subword units](https://arxiv.org/abs/1508.07909),
[word2vec](https://arxiv.org/abs/1301.3781).

## Ship It

`outputs/skill-tokenizer-check.md` shows how a text splits into tokens and flags words that shatter into letters.

## Exercises

1. A corpus has `low` 5 times and `lower` 2 times. Which pair is glued first, and how many tokens are left? On a tie, take the pair met first.
2. Split `talker` and `xyz` with the seven merges above. Is any letter lost?
3. Add `print(nearest("soup", vocab, E))` as the last line of `code/main.py`. Are all three words foods?

<details><summary>Answers</summary>

1. `l` + `o`. It appears 5 + 2 = 7 times, tied with `o` + `w`, and comes first. The 5 x 3 + 2 x 5 = 25 letters become 25 - 7 = 18 tokens.
2. `talk | e | r` and `x | y | z`. None is lost, because a letter with no merge stays a token.
3. No. It prints bread, noon and sweet. Only bread is a food, but the other two stand near food words in the sentences.

Site mission: `walking` becomes one token, because merge 8 glues `walk` + `ing`. `walker` stays `walk | e | r`.

</details>
