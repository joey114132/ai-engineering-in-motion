# Containers and Serving

> See why a model that answers fast still falls behind under load, and how batching and replicas fix it.

**Type:** Build   **Prerequisites:** a model behind an API, Python basics   **Time:** ~15 minutes

![Cover illustration for Containers and Serving](../assets/cover.jpg)

*AI-generated illustration (Z-Image Turbo)*

## In Plain Words

A barista grinds beans and wipes the machine before each round, however many cups it makes. Making one cup at a time, the line grows whenever customers arrive faster than that routine allows.

Waiting a few seconds to make several cups at once shares the routine, so the line stays short. A second barista works in parallel. A model server has the same two levers.

## Key Terms

- **Container**: a packaged program with everything it needs, run in isolation from other programs on the machine.
- **Replica**: one running copy of a service, started from the same container image.
- **Batching**: running several requests through the model in one call.
- **Latency**: the time from sending a request to getting its answer.
- **Readiness check**: a test that keeps traffic away from a copy until its model has loaded.

## The Problem

Your model answers one request in 25 ms, so you expect forty requests a second. At sixty a second the line grows without end. Users wait seconds for an answer, although the model never got slower.

## The Concept

Serving is a queue, and batching or more replicas stop it from growing.

```text
one model call: 20 ms setup + 5 ms per request

requests per call    time    served in 1 s
1                    25 ms   1000 / 25 = 40
2                    30 ms   2000 / 30 = 66.7
8                    60 ms   8000 / 60 = 133
two copies, 1 each   25 ms   2 x 40    = 80

60 requests arrive each second
one by one: 60 - 40 = 20 pile up per second
after 10 s: 20 x 10 = 200 in line
the last one waits 200 x 25 ms = 5 s
(4.8 s in the simulation)
```

[![One-by-one latency climbs while batching and two replicas stay flat](../assets/clip.gif)](../assets/clip.mp4)

*One by one (orange) climbs. A batch of 8 (blue) and two replicas (green) stay low.*

![An image becomes a container, passes a ready check, then gets traffic](../assets/diagram-image-to-traffic.gif)

*A container (purple) gets traffic (green) only after the ready check (yellow).*

![Requests are grouped into a batch and share one model call](../assets/diagram-batching.gif)

*Waiting requests (yellow) form a batch (purple) and share one call (blue).*

![Latency over time for three setups, and requests served by batch size](../assets/fig-latency-and-throughput.gif)

*Left: same colors, log scale. Right: two requests per call beat the 60 arriving (dashed).*

<details><summary>The math (optional)</summary>

A call with `n` requests costs `20 + 5n` ms and serves `1000n / (20 + 5n)` per second.

p95 is the latency that 95% of requests stay under. It is 4486 ms one by one, 72 ms batched and 78 ms with two replicas.

</details>

## Build It

The server takes the oldest waiting request, then waits until the batch is full or `max_wait` ms pass. Work goes to the replica that is free first, and one still loading is not free yet.

```python
SETUP, PER_ITEM = 20.0, 5.0

# cost(1) -> 25.0 ms, cost(8) -> 60.0 ms
def cost(n):
    return SETUP + PER_ITEM * n

# arrivals at 0, 2, 4 and 100 ms, batch of up to 8, wait up to 10 ms
# simulate([0, 2, 4, 100], 8, 10) -> ([45.0, 43.0, 41.0, 35.0], [3, 1])
def simulate(a, max_batch, max_wait, replicas=1, ready_at=None):
    free = list(ready_at) if ready_at else [0.0] * replicas
    lat, sizes, i = [0.0] * len(a), [], 0
    while i < len(a):
        r = min(range(len(free)), key=free.__getitem__)
        t0 = max(free[r], a[i])            # a replica is free and a request waits
        full = a[i + max_batch - 1] if i + max_batch <= len(a) else math.inf
        close = max(t0, min(full, a[i] + max_wait))
        j = i
        while j < len(a) and j - i < max_batch and a[j] <= close:
            j += 1
        done = close + cost(j - i)         # the whole batch finishes together
        for k in range(i, j):
            lat[k] = done - a[k]
        free[r] = done
        sizes.append(j - i)
        i = j
    return lat, sizes
```

```bash
cd ai-engineering-in-motion
python3 -m pytest phases/16-ai-infrastructure-and-deployment/01-containers-and-serving -q
python3 phases/16-ai-infrastructure-and-deployment/01-containers-and-serving/code/main.py
```

## Use It

Docker builds the image, and Kubernetes keeps replicas running and holds traffic back until a readiness probe passes. Triton's dynamic batcher groups requests like `max_batch`.

Sources: [Docker get started](https://docs.docker.com/get-started/),
[Kubernetes probes](https://kubernetes.io/docs/tasks/configure-pod-container/configure-liveness-readiness-startup-probes/),
[Triton model configuration](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/model_configuration.html).

## Ship It

`outputs/skill-serving-check.md` reviews a model service for batching, replica count and readiness settings.

## Exercises

1. How many requests per second does a batch of 4 serve? Can it keep up with 90 arriving each second?
2. In `code/main.py`, change `max_batch=8, max_wait=10` to `max_batch=8, max_wait=0`. Does the mean batch drop to 1?
3. Change `replicas=2)` to `replicas=2, ready_at=[0.0, 3000.0])`, so one copy loads for 3 s. What happens to the p95 of two replicas?

<details><summary>Answers</summary>

1. 4000 / (20 + 5 x 4) = 100 per second, so yes.
2. No, it goes from 2.1 to 1.9. While the server is busy, requests pile up and still leave together.
3. It rises from 78 ms to 656 ms. For 3 s one copy serves 40 a second alone while 60 arrive.

Site mission: only the batch of 8, with a p95 of 101 ms. One by one serves 40 and two replicas 80, both under 100, so their lines grow.

</details>
