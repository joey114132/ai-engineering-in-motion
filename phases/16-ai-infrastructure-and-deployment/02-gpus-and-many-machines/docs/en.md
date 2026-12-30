# GPUs and Many Machines

> Split one training batch across several workers, check that the answer does not change, and see why more workers stop paying off.

**Type:** Build   **Prerequisites:** gradient descent, the idea of a GPU   **Time:** ~20 minutes

![Cover illustration for GPUs and Many Machines](../assets/cover.jpg)

*AI-generated illustration (Z-Image Turbo)*

## In Plain Words

Imagine sorting a huge pile of mail with friends. You deal the pile out, each person counts their own stack, and then everyone compares tallies to get the grand total.

Dealing out the pile makes counting fast. Comparing tallies takes time that does not shrink as friends join. So each new friend helps a little less than the last.

## Key Terms

- **Shard**: the slice of a batch that one GPU works on.
- **Data parallelism**: every GPU holds the full model and trains on its own shard.
- **All-reduce**: a step where every GPU ends up with the average of all the gradients.
- **Speedup**: how many times faster a step is than on one GPU.

## The Problem

A step on one GPU takes 128 ms. You add GPUs expecting a step 16 times faster. The GPUs spend more and more of each step talking to each other, so 16 GPUs make it only 2.8 times faster.

## The Concept

Data parallelism changes nothing about what is learned, only how fast.

```text
256 examples x 0.5 ms = 128 ms on 1 GPU
sharing gradients among k GPUs:
2 x (k - 1) / k x 20 ms

4 GPUs:   compute  128 / 4        = 32 ms
          share    2 x 3/4 x 20   = 30 ms
          total 62 ms, 128 / 62 = 2.06x faster
16 GPUs:  compute  128 / 16       = 8 ms
          share    2 x 15/16 x 20 = 37.5 ms
          total 45.5 ms, 128 / 45.5 = 2.81x

average two shards, weighted by their rows
3 rows with gradient 2, 1 row with gradient 6
(3 x 2 + 1 x 6) / 4 = 3    not (2 + 6) / 2 = 4
```

[![Lines from one worker and four workers lie on top of each other while training](../assets/clip.gif)](../assets/clip.mp4)

*Each dot color is one worker's shard. The gray line (1 worker) and black line (4 workers) stay together.*

![A batch is dealt out, gradients are averaged, every GPU takes the same step](../assets/diagram-parallel-step.gif)

*Shards (yellow) go to GPUs (blue), then gradients are averaged (purple).*

![Compute time shrinks with more GPUs while communication time stays](../assets/diagram-compute-vs-comms.gif)

*From 1 GPU (blue) to 16 (red), compute shrinks but communication does not.*

![Time per step split into compute and communication, and speedup against GPU count](../assets/fig-speedup.gif)

*Left: compute (blue), communication (orange). Right: real speedup (blue), ideal (dashed).*

<details><summary>The math (optional)</summary>

An all-reduce over a ring costs `2(k−1)/k × 20` ms, a form NCCL's own documentation uses. It nears 40 ms as `k` grows, so the speedup stays below `128 / 40 = 3.2` however many GPUs you add. Efficiency is the speedup divided by `k`.

</details>

## Build It

Each worker finds the gradient of its own shard. The average is weighted by shard size, so it matches one big batch.

```python
# shard([1, 2, 3, 4, 5], 2) -> [[1, 3, 5], [2, 4]]
def shard(rows, k):
    return [rows[i::k] for i in range(k)]

# the gradient [dw, db] of one worker's rows
# grad(0, 0, [(1, 3), (2, 5)]) -> [-13.0, -8.0]
def grad(w, b, rows):
    err = [(w * x + b - y, x) for x, y in rows]
    return [2 * sum(e * x for e, x in err) / len(rows), 2 * sum(e for e, _ in err) / len(rows)]

# allreduce([[2, 0], [6, 0]], [3, 1]) -> [3.0, 0.0]
def allreduce(grads, sizes):
    total = sum(sizes)
    return [sum(g[i] * n for g, n in zip(grads, sizes)) / total for i in range(2)]
```

The tests check that one worker and four workers produce the same loss at every step.

```bash
cd ai-engineering-in-motion
python3 -m pytest phases/16-ai-infrastructure-and-deployment/02-gpus-and-many-machines -q
python3 phases/16-ai-infrastructure-and-deployment/02-gpus-and-many-machines/code/main.py
```

## Use It

PyTorch's DistributedDataParallel runs this loop on real GPUs. Ray runs Python functions as tasks across a cluster of machines, and Kubernetes schedules the GPUs.

Sources: [PyTorch DDP tutorial](https://pytorch.org/tutorials/beginner/ddp_series_intro.html),
[NCCL performance notes](https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md),
[Ray Core walkthrough](https://docs.ray.io/en/latest/ray-core/walkthrough.html).

## Ship It

`outputs/skill-scaling-check.md` checks a multi-GPU plan for its expected speedup and its communication share.

## Exercises

1. How long does a step take on 8 GPUs, and what is the speedup?
2. One shard has 240 rows and gradient 1, the other 16 rows and gradient 9. What are the weighted and the plain average?
3. In `code/main.py`, change `= 256, 0.5` to `= 1024, 0.5`. What is the speedup on 16 GPUs now?

<details><summary>Answers</summary>

1. 128 / 8 + 2 x 7/8 x 20 = 16 + 35 = 51 ms. The speedup is 128 / 51 = 2.51.
2. Weighted: (240 x 1 + 16 x 9) / 256 = 1.5. Plain: (1 + 9) / 2 = 5, far too much weight on 16 rows.
3. 7.37, up from 2.81. Compute per step is 4 times longer, but sharing still takes 37.5 ms, so it is a smaller part of the step.

Site mission: 65%. Sharing now takes 8.75 ms instead of 35 ms, so a step takes 24.8 ms and the speedup is 5.17.

</details>
