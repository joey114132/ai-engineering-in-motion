# A Neural Network from Scratch

> Watch a tiny network teach itself a pattern that no single straight line can separate.

**Type:** Build   **Prerequisites:** vectors and matrices, gradients and descent   **Time:** ~15 minutes

![Cover illustration for A Neural Network from Scratch](../assets/cover.jpg)

*AI-generated illustration (Z-Image Turbo)*

## In Plain Words

A neural network is a stack of small dials that turn an input into a guess. Picture sorting marbles into two jars where the right jar depends on two traits together, so no straight divider works.

A hidden layer first bends the picture until one divider can work. After a wrong guess, backpropagation hands the blame back to every dial, and each dial turns a little to shrink the error.

## Key Terms

- **Hidden layer**: a middle row of units that reshapes the input before the final guess.
- **Activation**: a bend, such as tanh, applied to each unit so stacked layers can learn curves.
- **Loss**: one number for how wrong the guesses are. Training tries to push it down.
- **Backpropagation**: the chain rule run backward, giving every weight its share of the blame.
- **Learning rate**: how far each weight moves along its blame per step.

## The Problem

XOR says yes when exactly one of two inputs is on. Plotted, the two yes points sit on opposite corners, so a single line always gets one corner wrong. How can a model learn it?

## The Concept

This hand-made network solves XOR with two hidden units:

```text
hidden unit OR:  1 if at least one input is on
hidden unit AND: 1 if both inputs are on
answer = OR - AND

inputs  OR  AND  answer
0, 0    0   0    0 - 0 = 0
0, 1    1   0    1 - 0 = 1
1, 0    1   0    1 - 0 = 1
1, 1    1   1    1 - 1 = 0

training finds such weights by small nudges:
new = old - learning rate x its blame
0.4 = 0.5 - 0.5 x 0.2
```

Real AI models are this same loop at a huge scale: guess, measure the loss, send blame back, nudge the weights.

[![The decision region bends around four points as the network trains](../assets/clip.gif)](../assets/clip.mp4)

*Red means the network says 1, blue 0. The red region bends to hold the orange corners (answer 1) but not the blue ones (answer 0).*

![One training step goes forward, then blame flows back](../assets/diagram-train-step.gif)

*The guess goes forward and the blame comes back.*

![A hidden layer lets one line separate XOR](../assets/diagram-why-hidden.gif)

*Without a hidden layer (red) one line gets at most 3 of 4. With one: all 4 (green).*

![Loss against steps for three learning rates](../assets/fig-learning-rate.gif)

*Learning rate 0.1 is slow (grey), 0.5 steady (blue), and 60 throws the loss up (orange).*

<details><summary>The math (optional)</summary>

With a sigmoid output and cross-entropy loss, the blame at the output is `(out - y) / n`. The hidden blame is that, times the output weights, times the tanh slope `1 - h²`. A test compares every gradient with `(L(w+ε) - L(w-ε)) / 2ε` to 1e-6.

A coin flip has loss `ln 2 = 0.693`. Here the loss falls from 0.671 to 0.0016 in 3000 steps at learning rate 0.5.

</details>

## Build It

Forward pass, backward pass with the chain rule, then one downhill step.

```python
# X: the 4 input pairs, p: weights before training
# -> h: 4 rows of 4 hidden values, out: 0.500, 0.659, 0.464, 0.554
def forward(p, X):
    h = np.tanh(X @ p["W1"] + p["b1"])
    return h, sigmoid(h @ p["W2"] + p["b2"])

# -> one blame per weight, in the same shapes as p
def grads(p, X, Y):
    h, out = forward(p, X)
    d2 = (out - Y) / len(X)  # inputs 0, 1: (0.659 - 1) / 4 = -0.085
    d1 = (d2 @ p["W2"].T) * (1 - h ** 2)  # tanh slope is 1 - h^2
    return {"W2": h.T @ d2, "b2": d2.sum(0), "W1": X.T @ d1, "b1": d1.sum(0)}
```

```bash
cd ai-engineering-in-motion
python3 -m pytest phases/06-deep-learning/01-a-neural-network-from-scratch -q
python3 phases/06-deep-learning/01-a-neural-network-from-scratch/code/main.py
```

## Use It

PyTorch computes `grads` for any network with `loss.backward()`. Compare both on the same weights.

Sources: [PyTorch build the model](https://docs.pytorch.org/tutorials/beginner/basics/buildmodel_tutorial.html),
[Neural Networks and Deep Learning](http://neuralnetworksanddeeplearning.com/).

## Ship It

`outputs/skill-gradient-check.md` checks a hand-written backward pass against finite differences before any training run.

## Exercises

1. Untrained, the table's four rows give 0.500, 0.659, 0.464 and 0.554. Above 0.5 means 1. How many are right?
2. In `code/main.py`, change `train(init(), X, Y)` to `train(init(), X, Y, lr=0.01, steps=100)`. Then try `lr=0.5` and `lr=5`. Which loss is lowest?
3. `forward` swaps `np.tanh` for `sigmoid`, whose slope is `h * (1 - h)`. What changes in `grads`?

<details><summary>Answers</summary>

1. Two: (0, 0) and (0, 1). 0.464 should be above 0.5, and 0.554 should not.
2. `lr=5`, with 0.0034. `lr=0.5` reaches 0.1231 and `lr=0.01` only 0.6634.
3. `(1 - h ** 2)` becomes `(h * (1 - h))`. The network then still gets 4 of 4, with loss 0.0074.

Site mission: 3 of 4. One hidden unit makes only one bend, so one corner stays wrong.

</details>
