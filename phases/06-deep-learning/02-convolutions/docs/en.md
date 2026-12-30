# Convolutions

> See one small stencil slide over a picture and find the edges in it.

**Type:** Build   **Prerequisites:** vectors and matrices, a neural network from scratch   **Time:** ~15 minutes

![Cover illustration for Convolutions](../assets/cover.jpg)

*AI-generated illustration (Z-Image Turbo)*

## In Plain Words

A convolution slides a small window over a picture and scores every spot. Imagine pressing a stencil onto a photo at each place and asking how well the picture matches it.

The same stencil is used everywhere, so a pattern is found wherever it sits. A learned stencil first finds edges, and later layers combine edges into shapes.

## Key Terms

- **Kernel**: the small grid of weights that slides over the image. Its numbers are what the model learns.
- **Feature map**: the grid of scores the kernel makes, one per window position.
- **Stride**: how many pixels the window moves between scores.
- **Padding**: extra border pixels added so the window can also centre on the edge.
- **Pooling**: shrinking a map by keeping only the strongest score in each small block.

## The Problem

Turning an 8 by 8 image into a 6 by 6 map with a plain layer needs 2304 weights. An object moved one pixel looks like new input. How can a model learn an edge once and find it anywhere?

## The Concept

Image models reuse one small kernel everywhere, so they need far fewer weights and spot a pattern wherever it appears.

```text
dark pixel 0, bright pixel 1
each of the 3 kernel rows is -1 0 1,
so a score is right pixels minus left pixels

window over the left edge, each row 0 0 1:
-1 x 0 + 0 x 0 + 1 x 1 = 1, so 1 + 1 + 1 = 3
window inside the square, each row 1 1 1:
-1 x 1 + 0 x 1 + 1 x 1 = 0, so 0 + 0 + 0 = 0
window over the right edge, each row 1 0 0:
-1 x 1 + 0 x 0 + 1 x 0 = -1, so the sum is -3

places for a 3 wide window in 8 pixels:
8 - 3 + 1 = 6, so the map is 6 by 6
```

[![A kernel slides over an image and fills a feature map](../assets/clip.gif)](../assets/clip.mp4)

*The blue window slides and each score fills one cell (red positive, blue negative).*

![One window times the kernel gives one number](../assets/diagram-slide.gif)

*Multiply the window (blue) by the kernel (purple) and add up to one number (green).*

![A small CNN stacks convolution, pooling and a classifier](../assets/diagram-cnn-stack.gif)

*Nine shared weights replace thousands.*

![Image, edge map and pooled map side by side](../assets/fig-feature-maps.gif)

*Left edges score positive (red) and right edges negative (blue).*

<details><summary>The math (optional)</summary>

The output size is `(n + 2p - k) / s + 1`, with the division rounded down, for image size `n`, kernel size `k`, padding `p` and stride `s`. For `n = 8` and `k = 3` that is 6, or 8 with padding 1, or 3 with stride 2.

A dense layer to the same 6 by 6 map needs 64 times 36, which is 2304 weights. A test learns the kernel back from examples by gradient descent.

</details>

## Build It

Collect every window, then one matrix product scores them all.

```python
# patches(IMG, 3) -> 36 windows, each flattened to 9 numbers
def patches(img, k, stride=1, pad=0):
    if k > img.shape[0] + 2 * pad or k > img.shape[1] + 2 * pad:
        raise ValueError("kernel is bigger than the image")
    img = np.pad(img, pad)
    rows, cols = out_size(img.shape[0], k, stride), out_size(img.shape[1], k, stride)
    return np.array([img[i*stride:i*stride+k, j*stride:j*stride+k].ravel()
                     for i in range(rows) for j in range(cols)])

# conv2d(IMG, V) -> 6 by 6 map, its row 3 is 3 3 0 0 -3 -3
def conv2d(img, kern, stride=1, pad=0):
    n = out_size(img.shape[0], kern.shape[0], stride, pad)
    return (patches(img, kern.shape[0], stride, pad) @ kern.ravel()).reshape(n, -1)
```

```bash
cd ai-engineering-in-motion
python3 -m pytest phases/06-deep-learning/02-convolutions -q
python3 phases/06-deep-learning/02-convolutions/code/main.py
```

## Use It

PyTorch has `torch.nn.Conv2d` with the same kernel, stride and padding. Feed it the same kernel and compare its output with `conv2d`.

Sources: [d2l convolutional networks](https://d2l.ai/chapter_convolutional-neural-networks/index.html),
[PyTorch tutorials](https://docs.pytorch.org/tutorials/beginner/basics/intro.html).

## Ship It

`outputs/skill-conv-shape-check.md` computes the output size of a conv layer and the weights it saves.

## Exercises

1. A 5 by 5 kernel slides over a 10 by 10 image with stride 1 and no padding. What size is the map, and how many weights does the kernel have?
2. The 8 by 8 image gets padding 1, and the 3 by 3 window moves with stride 2. The size is (8 + 2 - 3) / 2 + 1, with the division rounded down. What size is the map?
3. In `code/main.py`, change `IMG[2:6, 2:6] = 1.0` to `IMG[2:6, 4:8] = 1.0`, which moves the square two columns right. What does row 3 of the feature map become?

<details><summary>Answers</summary>

1. 10 - 5 + 1 = 6, so 6 by 6, with 5 x 5 = 25 weights.
2. 7 / 2 rounds down to 3, and 3 + 1 = 4: 4 by 4.
3. 0 0 3 3 0 0. The left edge moves two columns. No window can cross the right edge, now at the border.

Site mission: top and bottom. `V.T` is lower minus upper pixels, so the top scores 3 and the bottom -3.

</details>
