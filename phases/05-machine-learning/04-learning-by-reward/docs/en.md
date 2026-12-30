# Learning by Reward

> Reinforcement learning: an agent learns what to do from rewards, with no answer key.

**Type:** Build   **Prerequisites:** Fit a Line, Draw a Boundary   **Time:** ~20 minutes

![Cover illustration for Learning by Reward](../assets/cover.jpg)

*AI-generated illustration (Z-Image Turbo)*

## In Plain Words

Think of training a dog. You never explain the trick. The dog tries things, and a treat tells it which tries were good. Over many tries it repeats what led to treats.

Reinforcement learning works like that. An agent acts, the world answers with a new situation and a reward, and the agent adjusts so that future rewards grow.

## Key Terms

- **Agent**: the learner that picks actions.
- **Reward**: a number the world gives after an action.
- **Q-value**: the expected total future reward of taking an action in a state.
- **Discount (gamma)**: how much a reward one step later is worth today.
- **Exploration**: sometimes trying a random action to find something better.

## The Problem

A corridor has six cells in a row. The agent starts at the left end and a reward waits at the right end. Moving left at the wall does nothing. The agent knows none of this and must find the shortest way.

## The Concept

Q-learning keeps a table of Q-values. After each move it nudges one entry toward the reward it just saw plus gamma times the best value of the next cell.

```text
gamma 0.9, nudge size (alpha) 0.5
every Q starts at 0

cell 4, first step into the goal, reward 1:
0 + 0.5 x (1 - 0) = 0.5
cell 3, next episode, on to cell 4, reward 0:
0 + 0.5 x (0.9 x 0.5 - 0) = 0.225
cell 4, into the goal again:
0.5 + 0.5 x (1 - 0.5) = 0.75

after many episodes
cell 4: 1.00
cell 3: 0.9 x 1.00 = 0.90
cell 2: 0.9 x 0.90 = 0.81
cell 1: 0.9 x 0.81 = 0.73
cell 0: 0.9 x 0.73 = 0.66
```

[![Episodes shrink to the shortest walk while Q-values spread from the goal](../assets/clip.gif)](../assets/clip.mp4)

*The first episode wanders for 26 steps. By episode 5 the agent walks 5, and values (blue bars) spread backward from the goal.*

![The agent and world loop](../assets/diagram-reward-loop.gif)

*Each move returns a new cell and a reward.*

![One Q-learning update in four steps](../assets/diagram-q-update.gif)

*The nudge (green) moves a Q-value toward a target built from the reward (purple).*

![Steps per episode and learned values](../assets/fig-steps-and-values.gif)

*A random walk, cut at 50 steps, averages 26 (orange line). Learned values (blue bars) are 1 beside the goal and shrink by gamma per cell back.*

<details><summary>The math (optional)</summary>

The update is Q(s, a) becomes Q(s, a) + alpha times (r + gamma times the best Q of the next cell - Q(s, a)).

With gamma 0.9, the reward arrives on the fifth move from cell 0, so it is discounted four times. The value settles near 0.9 to the power of 4, about 0.66.

</details>

## Build It

The environment is two lines: move, clip at the wall, reward at the goal.

```python
# cell s = 4, action a = 1 (right) -> 5, 1.0, True
# cell s = 0, action a = 0 (left)  -> 0, 0.0, False
s2 = min(max(s + (1 if a else -1), 0), GOAL)
return s2, float(s2 == GOAL), s2 == GOAL
```

The learning step is one update per move.

```python
# cell 4, first step into the goal: 0 + 0.5 * (1 + 0 - 0) = 0.5
Q[s, a] += alpha * (r + gamma * Q[s2].max() * (not done) - Q[s, a])
```

```bash
cd ai-engineering-in-motion
python3 -m pytest phases/05-machine-learning/04-learning-by-reward -q
python3 phases/05-machine-learning/04-learning-by-reward/code/main.py
```

## Use It

Real projects use Gymnasium for environments and Stable-Baselines3 for algorithms. Their agents follow the same loop: act, observe a reward, update.

Sources: [Gymnasium documentation](https://gymnasium.farama.org/).

## Ship It

`outputs/skill-reward-check.md` checks that a reward leads where you meant it to.

## Exercises

1. With gamma 0.5, what values do cells 4 down to 0 settle at?
2. In `code/main.py`, change `hist = train()` to `hist = train(eps=1.0)`, so every move is random. Does the learned policy change? Do the walks get shorter?
3. With gamma 0.9, the reward moves to cell 3. Which cells get which values?

<details><summary>Answers</summary>

1. 1, 0.5, 0.25, 0.125 and 0.0625. Each cell back halves the value, so far cells look nearly worthless.
2. The policy stays "right" in every cell. The walks do not get shorter: the last 20 episodes average 33.3 steps instead of 6.05.
3. Cell 2 gets 1, cell 1 gets 0.9 and cell 0 gets 0.81.

Site mission: the values shrink from 0.41, 0.61, 0.77, 0.89 and 1.00 to 0.00, 0.01, 0.06, 0.26 and 0.65. Smaller nudges spread the reward more slowly.

</details>
