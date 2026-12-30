# The Agent Loop

> Build the loop that lets a model call tools, read the results, and stop on its own or at a limit.

**Type:** Build   **Prerequisites:** Python functions   **Time:** ~15 minutes

![Cover illustration for The Agent Loop](../assets/cover.jpg)

*AI-generated illustration (Z-Image Turbo)*

## In Plain Words

An agent is a language model that can ask for help. Picture a student with a calculator: the student presses keys, reads the display, then presses more keys or writes the answer. That cycle repeats until the student says done.

A teacher also caps the number of tries, so a stuck student cannot press keys forever.

## Key Terms

- **Agent**: a program that lets a model choose an action, see its result, and repeat until it can answer.
- **Tool**: a function the agent may call, such as a weather lookup. The model asks for it by name and arguments.
- **Schema**: a typed description of a tool's name and arguments, shown to the model so it asks correctly.
- **Step limit**: a hard cap on how many times the loop may run before the program stops it.

## The Problem

Which of two cities is warmer? A model alone cannot know today's weather, so it must ask a tool, read the reply, and ask again. Who decides what happens next, and when does it stop?

## The Concept

An agent is a model inside a loop that runs its tool requests and feeds the results back.

```text
question: which is warmer, Oslo or Rome?

step 1  model asks: weather(Oslo)  tool: 3 C
step 2  model asks: weather(Rome)  tool: 14 C
step 3  model reads 14 > 3: "Rome is warmer"
2 tool calls + 1 answer = 3 steps

a stuck model with a limit of 4
steps 1 to 4: weather(Oslo), 3 C every time
then the code stops it, with no answer
```

[![The loop runs two tool calls and then answers](../assets/clip.gif)](../assets/clip.mp4)

*Requests are blue, tool replies brown, and the final answer green.*

![The agent loop](../assets/diagram-agent-loop.gif)

*The model (blue) calls a tool (yellow), reads the result, and ends with an answer (green).*

![From a function to a tool schema](../assets/diagram-tool-schema.gif)

*A function (gray) becomes a schema (blue), and each call is checked first (green).*

![A normal run and a run that never stops](../assets/fig-runs.gif)

*Blue is a tool call, green the answer. The step limit (orange) stops the second run.*

<details><summary>The math (optional)</summary>

A parameter is required when it has no default value. For `weather`, only `city` is required. Types map as str to string, int to integer, float to number and bool to boolean.

The check uses `type(v) is want`, so `True` is rejected for an integer even though Python treats it as 1.

</details>

## Build It

`schema` reads a function's signature. `call` checks a request against it and returns errors as text the model can read.

```python
# schema(weather) -> name "weather", city: string, celsius: boolean, required ["city"]
def schema(fn):
    ps = inspect.signature(fn).parameters
    return {"name": fn.__name__, "description": inspect.getdoc(fn),
            "parameters": {"type": "object", "properties": {n: {"type": JSON_TYPE[p.annotation]} for n, p in ps.items()},
                           "required": [n for n, p in ps.items() if p.default is p.empty]}}
```

`run` repeats until the model gives a final answer or the step limit is hit.

```python
# run(TASK, scripted_model) -> "Rome is warmer ...", 3 steps
# run(TASK, stuck_model, max_steps=4) -> stopped, 4 steps
def run(task, model, max_steps=6, log=None):
    messages = [{"role": "user", "content": task}]
    for step in range(1, max_steps + 1):
        out = model(messages)
        if "final" in out:
            return {"answer": out["final"], "steps": step, "stopped": False}
        obs = call(out["tool"], out["args"])  # "Oslo: 3 C"
        messages += [{"role": "assistant", "content": json.dumps(out)}, {"role": "tool", "content": obs}]
        if log is not None:
            log.append({"step": step, "tool": out["tool"], "args": out["args"], "observation": obs})
    return {"answer": "stopped: step limit reached", "steps": max_steps, "stopped": True}
```

```bash
cd ai-engineering-in-motion
python3 -m pytest phases/11-ai-agents/01-the-agent-loop -q
python3 phases/11-ai-agents/01-the-agent-loop/code/main.py
```

## Use It

Hosted model APIs take a schema like ours and reply with a tool name and arguments. Your code still runs the tool. Swap `scripted_model` for a real API call and keep the loop.

Sources: [Anthropic tool use](https://docs.anthropic.com/en/docs/build-with-claude/tool-use), [OpenAI function calling](https://platform.openai.com/docs/guides/function-calling), [ReAct](https://arxiv.org/abs/2210.03629).

## Ship It

`outputs/skill-agent-loop-check.md` reviews an agent loop for a step limit, argument checks and a replayable log.

## Exercises

1. A model looks up 4 cities, one per step, then answers. What is the smallest step limit that works?
2. For `def multiply(a: int, b: int = 2)`, which arguments does the schema require, and what are their types?
3. Add `print(call("weather", {"city": 5}))` as the last line of `code/main.py`. What comes back?

<details><summary>Answers</summary>

1. 5 steps: 4 tool calls and 1 answer. The limit must be at least 5.
2. Only `a`, because `b` has a default. Both are "integer".
3. `error: city must be string`. `call` checks the type first and returns text, so a model could read it and try again.

Site mission: "stopped: step limit reached" after 2 steps. Both temperatures were known, but the answer needed a third step. A limit that is too low cuts off a healthy run.

</details>
