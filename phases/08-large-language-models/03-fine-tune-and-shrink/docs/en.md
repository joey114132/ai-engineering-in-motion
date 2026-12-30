# Fine-Tune and Shrink

> Teach a big model something new by training a sliver, then shrink it by rounding.

**Type:** Build   **Prerequisites:** matrices, gradient descent   **Time:** ~15 minutes

![Cover illustration for Fine-Tune and Shrink](../assets/cover.jpg)

*AI-generated illustration (Z-Image Turbo)*

## In Plain Words

A frozen model is a printed poster. LoRA leaves the poster alone and trains a thin overlay on top, made of two small sheets multiplied together. The overlay carries the whole change.

Quantization then rounds every weight onto a coarse grid so the model fits in less memory. The grid step is set by the largest weight, so one huge outlier makes every small weight round more coarsely.

## Key Terms

- **Open weights**: a model whose trained numbers you can download and run yourself. Its license says how you may use it.
- **Fine-tuning**: continuing to train a pretrained model on your own examples so it learns a style or task.
- **LoRA**: fine-tuning that freezes the model and trains two small matrices whose product is added to a big one.
- **Quantization**: storing each weight with fewer bits. It saves memory but adds rounding error.

## The Problem

A model with billions of numbers will not fit in your laptop's memory, and training all of them costs too much. How can you train only a sliver, and store the result in less memory without wrecking it?

## The Concept

Both tricks lean on structure: a useful change is small in rank, and most weights are small.

```text
LoRA on one 4096 by 4096 layer, rank 8
every weight:  4096 x 4096 = 16,777,216
A and B only:  2 x 4096 x 8 = 65,536
that is 0.39 percent

round 0.3, -0.5 and 0.9 to 3 bits
3 bits give 3 steps on each side of zero
step = largest / 3 = 0.9 / 3 = 0.3
0.3 -> 0.3    -0.5 -> -0.6    0.9 -> 0.9

now make the largest weight 9.0
step = 9.0 / 3 = 3
0.3 -> 0      -0.5 -> 0       9.0 -> 9.0
one outlier wiped out the small weights

memory: 7 billion x 4 bits / 8 = 3.5 GB
```

[![Weights rounded to fewer and fewer bits as a staircase](../assets/clip.gif)](../assets/clip.mp4)

*Gray dots: original weights. Blue line: rounded ones. From 8 bits to 2 the stairs coarsen.*

![LoRA adds a small trained path next to a frozen layer](../assets/diagram-lora.gif)

*The frozen layer (gray) and small trained path (purple) see the same input. Their results add up (green).*

![One outlier sets a coarse step for the whole tensor](../assets/diagram-outlier.gif)

*Mean 8-bit error: one step for all 0.061 (red), per block 0.0085 (green).*

![LoRA loss by rank and rounding error by bits](../assets/fig-rank-and-outlier.gif)

*Left: rank 1 (orange) stalls, rank 2 (blue) falls. Right: one step (orange), a step per block (blue).*

<details><summary>The math (optional)</summary>

LoRA replaces `W` by `W + B A`, where `A` is r by d and `B` is d by r. It trains `2dr` numbers instead of `d²`. `B` starts at zero, so training starts from the frozen model.

At `b` bits the grid has `2^(b-1) - 1` steps on each side of zero. At 8 bits that is 127, so an outlier of 30 gives a step of 30 / 127 = 0.236. With blocks, only one block gets it.

</details>

## Build It

`lora_fit` trains only `A` and `B`, and `quantize` rounds each block to its own grid.

```python
# W0 frozen, W1 wanted, both 8 by 8
# lora_fit(W0, W1, 2) -> loss falls from 1.737 to 0.00005
def lora_fit(W0, W1, r, steps=400, lr=0.05, seed=0):
    rng = np.random.default_rng(seed)
    d = W0.shape[0]
    A, B = rng.normal(0, 0.1, (r, d)), np.zeros((d, r))  # B is 0: start from W0
    X = rng.normal(size=(d, 64))       # 64 random inputs
    losses = []
    for _ in range(steps):
        E = (W0 + B @ A) @ X - W1 @ X  # how far off the outputs are
        losses.append(float((E**2).mean()))
        G = 2 * E @ X.T / E.size
        A, B = A - lr * B.T @ G, B - lr * G @ A.T  # W0 never changes
    return A, B, losses

# quantize([0.3, -0.5, 0.9], 3) -> 0.3, -0.6, 0.9
def quantize(w, bits, block=None):
    w = np.asarray(w, float)
    levels, size = 2 ** (bits - 1) - 1, block or w.size  # 3 bits: 3 levels
    out = np.empty_like(w)
    for i in range(0, w.size, size):
        chunk = w[i:i + size]
        step = np.abs(chunk).max() / levels or 1.0       # 0.9 / 3 = 0.3
        out[i:i + size] = np.round(chunk / step) * step
    return out
```

Rank 1 cannot match a rank 2 change, and its loss stalls.

```bash
cd ai-engineering-in-motion
python3 -m pytest phases/08-large-language-models/03-fine-tune-and-shrink -q
python3 phases/08-large-language-models/03-fine-tune-and-shrink/code/main.py
```

## Use It

PEFT trains LoRA on a real model, and Transformers loads quantized weights. First read an open model's card for its license and size.

Sources: [LoRA paper](https://arxiv.org/abs/2106.09685), [PEFT docs](https://huggingface.co/docs/peft/index),
[Transformers quantization](https://huggingface.co/docs/transformers/main/en/quantization/overview),
[LLM.int8()](https://arxiv.org/abs/2208.07339).

## Ship It

`outputs/skill-lora-and-quantization-check.md` plans a LoRA run and checks a quantization for outliers.

## Exercises

1. How many numbers does rank 4 LoRA train on a 512 by 512 layer? What share is that?
2. How much memory do 13 billion weights take at 8 bits, and at 4?
3. The change in this lesson has rank 2. If it had rank 3, which LoRA rank could match it, and what would rank 2 do?

<details><summary>Answers</summary>

1. 2 x 512 x 4 = 4,096 of 262,144, which is 1/64 or about 1.6 percent.
2. 13 GB at 8 bits, one byte per weight. 6.5 GB at 4.
3. Rank 3. Rank 2 would stall above zero, as rank 1 does here, because it cannot express the change.

Site mission: at 8 bits the error with one step falls from 0.061 to 0.0078. The largest weight is now an ordinary 3.9, so the step shrinks.

</details>
