# A Recommender

> Build three recommenders on a likes matrix, hide one liked item per user, and keep only what beats the popularity baseline.

**Type:** Build   **Prerequisites:** 18/02 A Knowledge Assistant   **Time:** ~15 minutes

![Cover illustration for A Recommender](../assets/cover.jpg)

*AI-generated illustration (Z-Image Turbo)*

## In Plain Words

A recommender guesses what you will like next. Picture a shop assistant who looks at your picks and points at what similar shoppers chose. To test the assistant fairly, secretly hide one thing you liked and see if it shows up. The lazy rival is a sign saying "most popular items". If the assistant cannot beat the sign, send the assistant home.

## Key Terms

- **Popularity baseline**: a recommender that shows every user the items with the most likes overall.
- **Hold-out**: a liked item hidden from the data on purpose, so it can test the recommender.
- **Hit rate at k**: the share of users whose hidden item appears in their top k recommended items.
- **Item-item similarity**: a score saying two items are alike because the same users like both.
- **Matrix factorization**: describing each user and item with a few learned numbers, then multiplying them to score every pair. SVD is one way.

## The Problem

You have a matrix of who liked what. Which method should you ship, and how do you know it beats the most popular items?

## The Concept

Compare every method on the same hidden items, and never recommend something the user already liked.

```text
likes: tea 4, mug 4, hat 9
3 people like both tea and mug
2 people like both tea and hat

similarity = both / sqrt(likes x likes)
tea and mug  3 / sqrt(4 x 4) = 0.75
tea and hat  2 / sqrt(4 x 9) = 0.33

for someone who likes only tea
most popular list  hat (9 likes)
item-item          mug (0.75)

289 hidden items, found in the top 10
popularity  126 / 289 = 0.44
item-item   174 / 289 = 0.60
plain SVD   119 / 289 = 0.41
```

[![One user's liked items, a hidden item, and each method's top ten](../assets/clip.gif)](../assets/clip.mp4)

*Blue squares are liked, the dashed box is hidden, and orange marks a method's top ten. Only item-item catches it.*

![Hide one like per user, score, then count hits](../assets/diagram-holdout-flow.gif)

*One like is hidden (purple), items are scored and listed (blue), and a hit is counted (green).*

![Item-item passes the popularity bar and plain SVD does not](../assets/diagram-popularity-gate.gif)

*Popularity (gray) is the bar. Item-item (green) clears it, plain SVD (red) does not.*

![Hit rate for three methods at three list lengths](../assets/fig-hit-rate-by-method.gif)

*Gray is popularity, blue item-item, orange plain SVD. At top 5 item-item only ties.*

<details><summary>The math (optional)</summary>

The likes are synthetic: 300 users, 60 items, four taste groups and six items that 36 to 40% of all users like. 289 users have at least 3 likes, so 289 items are hidden.

Hits for popularity, item-item and plain SVD are 102, 104 and 81 at top 5, and 166, 236 and 179 at top 20.

With 289 users the error of a rate near 0.44 is about 0.03. The gap at top 10, 48 / 289 = 0.17, is far larger, and the 2 hits at top 5 are noise.

</details>

## Build It

Score every item, mask the ones the user already likes, and take the top ten.

```python
# likes tea 4, mug 4, hat 9 as in the box above:
# a user who likes only tea scores tea 0, mug 0.75, hat 0.33
def item_item(train):
    norm = np.linalg.norm(train, axis=0) + 1e-9
    sim = (train.T @ train) / np.outer(norm, norm)
    np.fill_diagonal(sim, 0)
    return train @ sim

# scores [0.2, 0.9, 0.5], item 1 already liked, k=2 -> [2, 0]
def top_k(scores, train, k=K):         # K = 10
    s = scores.copy()
    cold = np.abs(s).sum(axis=1) == 0  # users with no likes
    s[cold] = popularity(train)[cold]
    s[train > 0] = -np.inf             # never recommend a liked item
    return np.argsort(-s, axis=1)[:, :k]
```

A user with no likes scores zero everywhere, so `top_k` gives them the popularity list.

```bash
cd ai-engineering-in-motion
python3 -m pytest phases/18-real-world-ai-projects/04-a-recommender -q
python3 phases/18-real-world-ai-projects/04-a-recommender/code/main.py
```

## Use It

MovieLens data and library models such as `implicit` go through the same check: hit rate against popularity.

Sources: [GroupLens MovieLens datasets](https://grouplens.org/datasets/movielens/),
[implicit docs](https://benfred.github.io/implicit/),
[Neural Collaborative Filtering](https://arxiv.org/abs/1708.05031).

## Ship It

`outputs/skill-recommender-baseline-check.md` reviews a recommender for a hold-out, a popularity baseline and seen-item filtering.

## Exercises

1. Four users have the hidden items B, D, A and C. Their top-2 lists are A B, A C, A B and D C. What is the hit rate at 2, and at 1?
2. Likes are tea 5, mug 8 and hat 3. A new user has no likes. What does `top_k` return for k = 2?
3. In `main.py`, change `compare().items()` to `compare(1).items()` for new random data. Does item-item still lead?

<details><summary>Answers</summary>

1. At 2: users 1, 3 and 4 are hits, 3 / 4 = 0.75. At 1: only user 3, 1 / 4 = 0.25.
2. Mug, then tea, the two most popular items.
3. Yes. It prints 0.45 for popularity, 0.61 for item-item and 0.40 for SVD.

Site mission: neither. Rank 2 gives 0.43 and rank 8 gives 0.38, and popularity stays at 0.44.

</details>
