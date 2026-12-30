# Model Hubs and Servers

> Download an exact model version, then keep the GPU busy while many people use it.

**Type:** Build   **Prerequisites:** Chains and Graphs   **Time:** ~15 minutes

![Cover illustration for Model Hubs and Servers](../assets/cover.jpg)

*AI-generated illustration (Z-Image Turbo)*

## In Plain Words

A model hub is a library of editions. The branch name means "newest edition", and a commit id is one exact printing.

A model server is a cafe with a few chairs. If every group must leave together, the quick eaters sit idle until the slowest one finishes. A good cafe seats a waiting guest as soon as any chair empties.

## Key Terms

- **Hub**: a website that keeps model files in versioned folders and lets programs download them.
- **Commit id**: a code naming one exact saved version of those files. It never changes.
- **Slot**: one place in the running batch where the model writes one reply.
- **Continuous batching**: the server refills a slot the moment its reply ends, instead of waiting for the whole batch.
- **KV cache**: memory holding what the model already read, so it need not read it again for each new token.

## The Problem

Six users ask for replies of different lengths. A server that works in fixed groups of three makes the short replies wait for the long one. How can it finish them sooner?

## The Concept

A real AI product downloads one pinned model and serves many users, so every idle slot turns into waiting time for someone.

```text
replies of 8, 2, 2, 7, 2, 2 tokens, 3 slots

static: groups of three leave together
group 1 ends with its longest:   step 8
group 2 needs 7 more:    8 + 7 = step 15

continuous: a free slot is refilled at once
slot 0:  8             ends at step 8
slot 1:  2 + 7         ends at step 9
slot 2:  2 + 2 + 2     ends at step 6

busy = tokens written / (steps x slots)
static:      23 / (15 x 3) = 51%
continuous:  23 / (9 x 3)  = 85%
```

[![Six replies filling three slots, static against continuous batching](../assets/clip.gif)](../assets/clip.mp4)

*Each color is one reply. Gray stripes are a slot waiting.*

![A branch name resolves to a fixed commit id](../assets/diagram-hub.gif)

*A branch (yellow) moves. A commit id (green) stays.*

![A scheduler refills slots and hands out KV blocks](../assets/diagram-server.gif)

*The scheduler (purple) refills slots (green) and gives out blocks (yellow).*

![Finish step per reply and KV memory held](../assets/fig-latency-and-memory.gif)

*Left: static (orange) against continuous (blue). Right: reserved memory (orange) against small blocks (blue).*

<details><summary>The math (optional)</summary>

The KV cache needs one place per token. Reserving 8 places per reply holds 6 × 8 = 48. Blocks of 2 need 4 + 1 + 1 + 4 + 1 + 1 = 12 blocks, which is 24 places for 23 tokens.

</details>

## Build It

Pushing the same repo again moves the branch, while the old commit id still returns the old files.

```python
# inside class Hub
# pull("org/tiny") -> the newest id and its files
# pull("org/tiny", "b52feb4") -> always the same files
def pull(self, repo, ref="main"):
    cid = self.branches.get((repo, ref), ref)  # a branch name, or already an id
    return cid, self.commits[(repo, cid)]
```

The continuous scheduler fills free slots, advances one step, and frees finished slots.

```python
# continuous([5, 1, 3], 2) -> {1: (1, 0, 1), 2: (1, 1, 4), 0: (0, 0, 5)}
# reply 2 took slot 1 from step 1 to step 4
def continuous(lengths, slots):
    free, waiting, running, out, t = list(range(slots)), list(range(len(lengths))), {}, {}, 0
    while waiting or running:
        while waiting and free:
            running[waiting.pop(0)] = [free.pop(0), t, 0]
        t += 1
        for i in list(running):
            s, t0, done = running[i]
            if done + 1 == lengths[i]:     # finished: note it and free the slot
                out[i] = (s, t0, t)
                free = sorted(free + [s])
                del running[i]
            else:
                running[i][2] += 1         # one more token written
    return out
```

```bash
cd ai-engineering-in-motion
python3 -m pytest phases/12-ai-frameworks-and-libraries/02-model-hubs-and-servers -q
python3 phases/12-ai-frameworks-and-libraries/02-model-hubs-and-servers/code/main.py
```

## Use It

Hugging Face is the main model hub, and `huggingface_hub` downloads from Python. Transformers loads a pretrained model through one `pipeline` call. vLLM serves on GPUs with PagedAttention and continuous batching. Ollama runs quantized models on a laptop.

Sources: [Hugging Face Hub documentation](https://huggingface.co/docs/hub/index),
[Transformers documentation](https://huggingface.co/docs/transformers/index),
[PagedAttention paper](https://arxiv.org/abs/2309.06180), [Ollama](https://ollama.com/).

## Ship It

`outputs/skill-pick-a-model-server.md` pins a model version and picks between a laptop runner and a GPU server.

## Exercises

1. Replies of 5, 1, 1 and 3 tokens use 2 slots. How many steps, static and continuous?
2. In `code/main.py`, change `L = [8, 2, 2, 7, 2, 2]` to `L = [4, 4, 4, 4, 4, 4]`. Why do both tie?
3. After new files are pushed to `main`, what does `pull` return for `main`, and for the old commit id?

<details><summary>Answers</summary>

1. Static: groups 5, 1 and 1, 3 give 5 + 3 = 8. Continuous: slot 0 takes 5 and slot 1 takes 1 + 1 + 3 = 5, so step 5.
2. Both take 8 steps at 100% busy. No reply ends early, so no slot is ever free to refill.
3. With `main`, the new files. With the old id, the old files.

Site mission: static 17 steps, 8 + 7 + 2. Continuous 12 steps. Fewer slots slow both, but continuous stays busier, 96% against 68%.

</details>
