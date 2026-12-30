# Chains and Graphs

> Wire model steps into a fixed line, then add a loop that checks its own answer.

**Type:** Build   **Prerequisites:** Phase 11, the agent loop   **Time:** ~15 minutes

![Cover illustration for Chains and Graphs](../assets/cover.jpg)

*AI-generated illustration (Z-Image Turbo)*

## In Plain Words

A chain of steps is like a cafeteria line. Every tray visits the same stations in the same order.

A graph is like a cook who tastes the soup and goes back to the pot when it needs salt. The line never looks back, but the cook picks the next step from what the tasting found, so the work repeats only while something is missing.

## Key Terms

- **Chain**: steps that always run in the same order, each one passing its result to the next.
- **State**: the shared notes of one run, such as the question, the answer so far and what is still missing.
- **Node**: one step in a graph. It reads the state and returns an updated copy.
- **Edge**: the link that says which node runs next. It can be fixed or chosen from the state.
- **Chunk**: one small piece of a document, here a sentence, that a search can find.

## The Problem

An answer must mention three facts, but the first search finds only one sentence. A chain runs once and hands back that thin answer. How does the program notice the gap and fetch the rest?

## The Concept

Real AI products need steps that check their own work, so libraries let you draw the steps as a chain or as a graph.

```text
three keys to cover: stores, embedded, nearest

step  node    result
1     draft   finds "stores"        1 of 3
2     check   missing: embedded, nearest
3     revise  adds "embedded"       2 of 3
4     check   missing: nearest
5     revise  adds "nearest"        3 of 3
6     check   nothing missing, so done

steps = draft + check + 2 for each revise
      = 2 + 2 x 2 = 6
the chain stops after step 2 with 1 of 3
```

[![The graph visiting draft, check and revise until all three keys are covered](../assets/clip.gif)](../assets/clip.mp4)

*Yellow marks the node running now. Green means done.*

![A chain runs three boxes once](../assets/diagram-chain.gif)

*One search (purple) leaves the answer (red) with one key.*

![A graph loops from check to revise and back](../assets/diagram-graph.gif)

*The check (yellow) chooses between revising (purple) and finishing (green).*

![Keys covered after each step, chain against graph](../assets/fig-keys-covered.gif)

*The chain (orange) stops at one key. The graph (blue) keeps going to three.*

<details><summary>The math (optional)</summary>

A chain is function composition: `(f | g)(x) = g(f(x))`. A graph is a loop. Run the node, store the new state, then follow its edge to the next node until the edge says END. A `max_steps` cap stops a loop that never passes.

</details>

## Build It

A step pipes into the next one, and a search picks the sentence sharing the most words with the question.

```python
# (Step(draft) | Step(check))(state) runs draft, then check
class Step:
    def __init__(self, fn): self.fn = fn
    def __call__(self, x): return self.fn(x)
    def __or__(self, other): return Step(lambda x: other(self(x)))

# retrieve(SENTS, "embedded") -> "The query is embedded the same way"
def retrieve(sents, question):
    return max(sents, key=lambda s: len(words(s) & words(question)))
```

The graph runner calls a node, saves the state, and asks the edge where to go.

```python
# run_graph(nodes, EDGES, {"question": q}, "draft") -> 6 steps in trace
def run_graph(nodes, edges, state, start, max_steps=20):
    node, trace = start, []
    while node != "END":
        if len(trace) >= max_steps:
            raise RuntimeError(f"graph still running after max_steps={max_steps}")
        state = nodes[node](state)
        trace.append((node, state))
        node = edges[node](state) if callable(edges[node]) else edges[node]  # "check" -> "revise" or "END"
    return state, trace
```

```bash
cd ai-engineering-in-motion
python3 -m pytest phases/12-ai-frameworks-and-libraries/01-chains-and-graphs -q
python3 phases/12-ai-frameworks-and-libraries/01-chains-and-graphs/code/main.py
```

## Use It

LangChain supplies the chain parts and a common model interface. LangGraph is a low-level framework for stateful agents: nodes, edges and a shared state like `run_graph`. LlamaIndex builds the chunk index for you.

Sources: [LangGraph overview](https://docs.langchain.com/oss/python/langgraph/overview),
[LangChain introduction](https://python.langchain.com/docs/introduction/),
[LlamaIndex documentation](https://docs.llamaindex.ai/en/stable/).

## Ship It

`outputs/skill-chain-or-graph.md` decides whether a task needs a graph and checks that every loop has a cap.

## Exercises

1. The first search covers 2 of 7 keys, and each revise adds one. How many steps does the graph run?
2. In `code/main.py`, change `max_steps=20` to `max_steps=4`. What happens?
3. Change `if s["missing"] else "END"` to `if len(s["missing"]) > 1 else "END"`, so one gap is allowed. What is the new path?

<details><summary>Answers</summary>

1. 5 keys are missing, so 5 revises: 2 + 2 x 5 = 12 steps.
2. It stops with `RuntimeError: graph still running after max_steps=4`. Nothing is returned, because the graph needs 6 steps.
3. Draft, check, revise, check: 4 steps, and `nearest` stays missing. A looser check is faster but accepts a thinner answer.

Site mission: 8 steps. The fourth key needs one more revise and one more check. The chain still stops at 2 steps, now with 3 keys missing.

</details>
