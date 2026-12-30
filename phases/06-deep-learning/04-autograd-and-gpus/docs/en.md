# Autograd and GPUs

> Build the machine that finds every gradient for you, and see why GPUs fit its math.

**Type:** Build   **Prerequisites:** a neural network from scratch   **Time:** ~15 minutes

![Cover illustration for Autograd and GPUs](../assets/cover.jpg)

*AI-generated illustration (Z-Image Turbo)*

## In Plain Words

Training needs the slope of the loss for every weight. Imagine writing down each step as you cook a dish, so you can read the list backward and see which ingredient changed the taste. That written list is what autograd keeps.

A GPU then runs the many independent multiplications on that list at once, like a kitchen with thousands of cooks.

## Key Terms

- **Gradient**: how much the output changes when one input is nudged a little.
- **Autograd**: code that records each operation, then walks the record backward to get every gradient.
- **Computation graph**: the recorded steps, with a node for each number and arrows from inputs to results.
- **Tensor**: an n-dimensional array of numbers that frameworks move between devices.
- **GPU**: a chip with thousands of small lanes, built to do many simple operations together.

## The Problem

Writing a backward pass by hand for every new model is slow and easy to get wrong. A model also runs vast numbers of multiplications. How can a framework get every gradient and still run fast?

## The Concept

PyTorch and TensorFlow record the graph, walk it backward, and hand the independent multiplies to a GPU.

```text
one neuron: out = tanh(w * x + b)
w = 0.8, x = 2, b = -1

forward
0.8 x 2 = 1.6
1.6 - 1 = 0.6
tanh(0.6) = 0.537

backward, from the output to the inputs
slope of tanh: 1 - 0.537 x 0.537 = 0.712
gradient of b: 0.712
gradient of w: 0.712 x 2 = 1.42    (times x)
gradient of x: 0.712 x 0.8 = 0.57  (times w)
```

[![Values flow forward through a graph, then gradients flow back](../assets/clip.gif)](../assets/clip.mp4)

*Blue values go forward, then orange gradients come back.*

![Autograd computes forward and then walks back](../assets/diagram-autograd.gif)

*The framework records each step (purple) and writes the backward pass for you (gradients in yellow).*

![A matmul splits into independent dot products](../assets/diagram-gpu-parallel.gif)

*No dot product (purple) waits for another, so each can run on its own lane (green).*

![Loop and vectorised matmul time against size](../assets/fig-loop-vs-vector.gif)

*One vectorised call (blue) beats a Python loop (orange) at every size.*

<details><summary>The math (optional)</summary>

The tanh slope is `1 - out²`. A value used twice adds both paths: `x·x` at x = 3 gives 6.

A 64 by 64 matmul is 64 x 64 = 4096 independent dot products and `2 × 64³ = 524288` operations. A test checks each gradient against a finite difference.

</details>

## Build It

Each operation stores a small function that sends its gradient back to its inputs.

```python
# Value(0.8) * Value(2.0) -> 1.6
# going back, 0.8 gets 2.0 times the gradient of the result
def __mul__(self, o):
    o = o if isinstance(o, Value) else Value(o)
    out = Value(self.data * o.data, (self, o))
    def back():  # d(ab)/da = b and d(ab)/db = a
        self.grad += o.data * out.grad
        o.grad += self.data * out.grad
    out._back = back
    return out
```

`backward()` walks `graph(out)` in reverse and calls each `_back`.

```bash
cd ai-engineering-in-motion
python3 -m pytest phases/06-deep-learning/04-autograd-and-gpus -q
python3 phases/06-deep-learning/04-autograd-and-gpus/code/main.py
```

## Use It

PyTorch does this with `loss.backward()`, and TensorFlow with `tf.GradientTape`. Both can use a GPU; PyTorch needs `.to("cuda")`. Compare `neuron` with the same numbers in PyTorch.

Sources: [PyTorch CUDA notes](https://docs.pytorch.org/docs/stable/notes/cuda.html),
[TensorFlow quickstart](https://www.tensorflow.org/tutorials/quickstart/beginner).

## Ship It

`outputs/skill-autograd-debug.md` checks a framework gradient against a finite difference and finds a broken graph.

## Exercises

1. By hand, give the neuron w = 0.5, x = 1 and b = -0.5. Find the output and all three gradients. (tanh(0) is 0.)
2. In `code/main.py`, write the line `out.backward()` twice in a row. Does `dw` double?
3. An n by n matmul has n x n dot products and 2 x n x n x n operations. Find both for n = 128. How many times more operations is that than for n = 64?

<details><summary>Answers</summary>

1. The sum is 0.5 x 1 - 0.5 = 0, so the output is 0 and the tanh slope is 1. The gradients are 1 for w, 0.5 for x and 1 for b.
2. No, it goes from 1.42 to 5.69, four times. The middle nodes keep their old gradients too, so more than one copy flows back. Reset every gradient to 0 first.
3. 16384 dot products and 4194304 operations, 8 times as many.

Site mission: it prints 12.0, and 3 x 2 x 2 = 12. Put this inside `class Value`:

```python
    def __pow__(self, n):
        out = Value(self.data ** n,
                    (self,))
        def back():
            self.grad += (
                n * self.data ** (n - 1)
                * out.grad)
        out._back = back
        return out
```

</details>
