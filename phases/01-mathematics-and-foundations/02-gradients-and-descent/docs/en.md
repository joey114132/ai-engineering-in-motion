# Gradients and Descent

> Learn how a model finds its best settings by feeling the slope and stepping downhill.

**Type:** Build   **Prerequisites:** high-school algebra, Vectors and Matrices, a little Python   **Time:** ~15 minutes

![Cover illustration for Gradients and Descent](../assets/cover.jpg)

*AI-generated illustration (Z-Image Turbo)*

## In Plain Words

Gradient descent finds a loss's lowest point by stepping downhill repeatedly. On a foggy hillside you feel only which way the ground tilts, and you stride farther where it is steeper.

A stride that is too long jumps over the valley floor and lands higher on the far slope. That slope is steeper, so the next jump is longer still.

## Key Terms

- **Loss**: one number that says how wrong a model is. Training tries to make it small.
- **Gradient**: the slope of the loss along each setting. It points uphill, so we step the other way.
- **Learning rate**: the number you multiply the slope by to get the step. Often written lr.
- **Gradient descent**: repeat "measure the slope, step against it" until the loss stops falling.
- **Curvature**: how sharply the loss bends. The sharper the bend, the smaller the safe learning rate.

## The Problem

A model has thousands of settings, and nobody sees the whole loss surface. You only know the loss and slope where you stand. How do you reach the bottom?

## The Concept

Learning rate decides whether a model learns, crawls or blows up.

[![Three paths down one valley at three step sizes](../assets/clip.gif)](../assets/clip.mp4)

*Grey crawls, green arrives at the star, orange jumps farther off.*

![The loop of measuring the slope and stepping](../assets/diagram-descent-loop.gif)

*Measure (blue), step (purple), repeat (green).*

One step by hand, from (-2, 1.5) toward the floor at (1, -0.5):

```text
slope = curvature x (spot - floor)
x: 2 x (-2 - 1)    = -6
y: 8 x (1.5 + 0.5) = 16

step with learning rate 0.1
x: -2 - 0.1 x (-6) = -1.4
y: 1.5 - 0.1 x 16  = -0.1

loss: 25 -> 6.4
```

Along y, with curvature 8, each step multiplies the distance from the floor by one number:

```text
lr 0.1: 1 - 0.1 x 8 = 0.2
  2 -> 0.4 -> 0.08    arrives

lr 0.3: 1 - 0.3 x 8 = -1.4
  2 -> -2.8 -> 3.92   flies off
```

Minus means you crossed over. The distance shrinks only while that number is between -1 and 1, so lr must stay below 2 / 8 = 0.25.

![Three step sizes on one valley](../assets/diagram-step-sizes.gif)

*Yellow 0.01 takes 226 steps, green 0.1 takes 21, red 0.3 never arrives.*

![Loss against step for four learning rates](../assets/fig-loss-by-rate.gif)

*Below lr 0.25 the loss falls; above (orange), it blows up. Each gridline down is 1,000 times smaller.*

<details><summary>The math (optional)</summary>

The loss is `f(x, y) = (x - 1)² + 4(y + 0.5)²`, and its slope is `(2(x - 1), 8(y + 0.5))`.

The distance shrinks when `|1 - lr * c| < 1` for each curvature c, which gives `lr < 2 / c`. The largest c decides.

</details>

## Build It

```python
CURVE = [2.0, 8.0]  # how sharply the loss bends along x and y

def grad(p):  # the slope at spot p: [-2, 1.5] -> [-6, 16]
    return [CURVE[0] * (p[0] - 1), CURVE[1] * (p[1] + 0.5)]

def step(p, g, lr):  # [-2, 1.5], [-6, 16], 0.1 -> [-1.4, -0.1]
    return [c - lr * gc for c, gc in zip(p, g)]

def lr_limit():  # 2 / 8 -> 0.25
    return 2 / max(CURVE)
```

`descend` repeats `step`. `num_grad` needs no formula; it nudges a number both ways:

```text
slope of x squared at 3
(3.01 x 3.01 - 2.99 x 2.99) / 0.02 = 6
```

```bash
cd ai-engineering-roadmap-guide
python3 -m pytest phases/01-mathematics-and-foundations/02-gradients-and-descent -q
python3 phases/01-mathematics-and-foundations/02-gradients-and-descent/code/main.py
```

## Use It

Libraries find the slope and offer step rules (optimizers): SGD, Adam.

Sources: [Dive into Deep Learning, calculus](https://d2l.ai/chapter_preliminaries/calculus.html),
[Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980).

## Ship It

`outputs/skill-learning-rate-check.md` checks a training run for a learning rate too small or too big.

## Exercises

1. By hand, take the second step from (-1.4, -0.1) at lr 0.1.
2. Start at (3, 3). Add `print([f(p) < 0.001 for p in descend([3.0, 3.0], 0.1, 30)].index(True))` at the end of `code/main.py`. Which step first gets the loss below 0.001?
3. Add `print(num_grad(lambda p: abs(p[0]), [0.0]))` there too. It prints 0. Why is that no true slope?

<details><summary>Answers</summary>

1. The slopes are 2 x (-2.4) = -4.8 and 8 x 0.4 = 3.2, so you land on (-0.92, -0.42).
2. Step 19, counting the start as step 0.
3. The slope is -1 left of 0 and +1 right of it. No single slope exists at 0.

Site mission: the limit is 0.1, and only 0.01 works. At 0.1 the number is 1 - 0.1 x 20 = -1, so y jumps between two spots forever.

</details>
