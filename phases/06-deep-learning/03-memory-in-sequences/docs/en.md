# Memory in Sequences

> See why a plain recurrent network forgets, and how gates and attention keep a signal alive.

**Type:** Build   **Prerequisites:** a neural network from scratch, convolutions   **Time:** ~15 minutes

![Cover illustration for Memory in Sequences](../assets/cover.jpg)

*AI-generated illustration (Z-Image Turbo)*

## In Plain Words

A recurrent network reads one word at a time and keeps a running note, the hidden state. Picture a note passed down a line of students who each rewrite it. After a few passes the first message is gone.

A gated cell puts a lock on the note: a gate decides what to keep. Attention skips the line and lets the last reader look straight at any earlier word.

## Key Terms

- **Hidden state**: the running note a recurrent network rewrites after reading each new input.
- **RNN**: a network that reuses the same step on every item of a sequence, carrying the hidden state along.
- **Gate**: a number between 0 and 1 that says how much of something to let through.
- **LSTM**: a recurrent cell with forget, input and output gates around a memory cell.
- **Attention**: a weighted look at every earlier item, so distant words are one hop away.

## The Problem

To write "keys ... are", the model must remember "keys" across many words. The note it carries is rewritten at every step, so the early words fade. How can a signal survive dozens of steps?

## The Concept

Language needs long memory, and the fixes are the gates inside LSTMs and the direct look of attention in transformers.

```text
plain RNN: new h = tanh(0.5 x old h + input)
step 1, a pulse of 1: tanh(1) = 0.762
step 2, silence: tanh(0.5 x 0.762) = 0.363
step 3, silence: tanh(0.5 x 0.363) = 0.180
step 12: 0.0003

gated cell: forget gate 0.95 keeps 95 percent
after 1 step:   0.95
after 2 steps:  0.95 x 0.95 = 0.90
after 23 steps: 0.31
with a gate of 0.5, after 23 steps: 0.0000001
```

[![Three curves show how much of an early pulse is left over time](../assets/clip.gif)](../assets/clip.mp4)

*The plain RNN (orange) loses the pulse fast. The gated cell (blue) fades slowly; attention (green) stays near 1.*

![A plain RNN multiplies the memory at every step](../assets/diagram-rnn-unrolled.gif)

*Each step keeps about half, so little is left after twelve (red).*

![A gated cell has forget, input and output gates](../assets/diagram-gates.gif)

*The forget gate (yellow) decides how much old memory stays.*

![Signal left after 24 steps against forget gate value](../assets/fig-forget-gate.gif)

*A forget gate near 1 keeps the signal for a long time (blue). The plain RNN (orange) stays near zero.*

<details><summary>The math (optional)</summary>

The gated cell with forget gate 0.95 leaves 0.718 at step 1, 0.483 at step 12 and about 0.28 at step 24. The memory keeps 0.31 (0.95 multiplied 23 times), and the output gate shows 0.28.

Attention gives the pulse's step a score of 6 and every other step 0, so its weight is `e^6 / (e^6 + T - 1)`. That is 0.95 at T = 24 steps, reached in one hop. A plain RNN needs 19 hops over 20 steps.

</details>

## Build It

Both cells run over the same pulse. The gated one multiplies old memory by the forget gate, not by a shrinking weight.

```python
# rnn_run([1, 0, 0]) -> 0.762, 0.363, 0.180
def rnn_run(xs, w=0.5, u=1.0):
    h, out = 0.0, []
    for x in xs:
        h = float(np.tanh(w * h + u * x))
        out.append(h)
    return out

# lstm_run([1, 0, 0]) -> 0.718, 0.697, 0.676
def lstm_run(xs, bf=logit(0.95)):
    c, out = 0.0, []
    for x in xs:
        f = sigmoid(bf)               # forget gate: the share of old memory that is kept
        i = sigmoid(8 * x - 4)        # input gate: opens for a real signal, nearly shut for silence
        c = f * c + i * np.tanh(5 * x)  # cell memory: kept part plus the new write
        out.append(float(sigmoid(3.0) * np.tanh(c)))  # output gate shows most of the memory
    return out

# after 12 steps: remembered(rnn_run, 12) -> 0.0003, remembered(lstm_run, 12) -> 0.483
def remembered(run, t, **kw):
    pulse, silent = run([1.0] + [0.0] * (t - 1), **kw), run([0.0] * t, **kw)
    return float(abs(pulse[-1] - silent[-1]))
```

```bash
cd ai-engineering-in-motion
python3 -m pytest phases/06-deep-learning/03-memory-in-sequences -q
python3 phases/06-deep-learning/03-memory-in-sequences/code/main.py
```

## Use It

PyTorch has `torch.nn.LSTM` with learned gates. Train it on a "repeat the first item" task and compare how far back it remembers.

Sources: [torch.nn.LSTM](https://docs.pytorch.org/docs/stable/generated/torch.nn.LSTM.html),
[Attention Is All You Need](https://arxiv.org/abs/1706.03762).

## Ship It

`outputs/skill-sequence-memory-check.md` probes how far back a sequence model remembers a signal.

## Exercises

1. A forget gate keeps 0.9 of the memory per step. After how many steps is less than half left?
2. In `code/main.py`, change `w: float = 0.5` to `w: float = 1.0`. What does the RNN now keep after 24 steps, and why not 1?
3. The pulse arrives at step 13 of 24. Which row printed by `main.py` shows what is left at the end?

<details><summary>Answers</summary>

1. 7 steps. 0.9 multiplied 6 times is 0.53, and 7 times is 0.48.
2. About 0.24 instead of 0. The memory is no longer halved, but tanh still shrinks it a little each step.
3. The row for 12 steps, since steps 13 to 24 are 12. The RNN keeps 0.0003 and the gated cell 0.483.

Site mission: no real difference. Both keep about 0.0000001, because a gate of 0.5 halves the memory at every step too.

</details>
