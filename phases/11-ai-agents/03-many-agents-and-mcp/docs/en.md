# Many Agents and MCP

> Let two agents check each other's work within a hard round cap, and let tools live behind a standard server.

**Type:** Build   **Prerequisites:** Memory and Planning   **Time:** ~15 minutes

![Cover illustration for Many Agents and MCP](../assets/cover.jpg)

*AI-generated illustration (Z-Image Turbo)*

## In Plain Words

Picture an editor and a writer. The writer hands in a draft, the editor lists what is wrong, and the writer fixes it. The editor says yes, or the deadline arrives and the work stops.

Tools are a shared toolbox in the hall. Any worker can ask what is inside and borrow one, using the same words every time.

## Key Terms

- **Multi-agent system**: several agents, each with its own job, that pass work to one another.
- **Critic**: an agent that checks a draft against written rules and lists every broken rule.
- **Round cap**: a hard limit on how many times the writer and critic may go back and forth.
- **MCP**: Model Context Protocol, a standard way for an agent to list and call tools on a server.
- **JSON-RPC**: the message format MCP uses. Each request has a method name and an id, and each reply carries that id.

## The Problem

An agent that judges its own work tends to approve it. A second agent with a checklist catches more. But two agents can argue forever, and teams wire tools differently.

## The Concept

A capped writer and critic loop gives a second opinion, and an MCP server gives every agent one way to find and call tools.

```text
task: at most 8 words, must name the Moon

round 1  "Here is a long friendly note
          about the sea and its rhythm"
          12 words, no Moon: 2 problems
round 2  "Tides follow the Moon's pull"
          5 words, Moon: 0 problems, accepted

stubborn writer: 2 problems in rounds 1, 2, 3
the cap of 3 stops it, not accepted

what the tool server replies
tool works            result, isError false
tool runs and fails   result, isError true
no such tool          error, code -32602
```

[![Two writers meet a critic, one passes and one hits the cap](../assets/clip.gif)](../assets/clip.mp4)

*Orange bars are problems. The thin green bar means none.*

![Writer and critic](../assets/diagram-writer-critic.gif)

*The writer (blue) drafts, the critic (yellow) lists problems, and the writer fixes them (green).*

![An agent talks to an MCP server](../assets/diagram-mcp.gif)

*The agent (blue) asks the server (green) for its tools, then one runs (yellow).*

![Problems per round and three kinds of reply](../assets/fig-rounds-and-replies.gif)

*Left: scripted writer green, stubborn writer orange. Right: tool worked (green), failed (amber), does not exist (orange).*

<details><summary>The math (optional)</summary>

A request is `{"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {...}}`, and the reply carries the same id. JSON-RPC error codes: -32601 means the method was not found and -32602 means invalid parameters, which MCP uses for an unknown tool.

</details>

## Build It

`critic` lists every broken rule. The tool server counts the words, and its `handle` gives one of the three replies above.

```python
# critic("Tides follow the Moon's pull") -> [], accepted
def critic(draft):
    problems = []
    if int(call_tool("count_words", text=draft)) > LIMIT:  # LIMIT is 8
        problems.append(f"too long: limit is {LIMIT} words")
    if "Moon" not in draft:
        problems.append("missing the word Moon")
    return problems
```

`refine` runs the writer and critic with a hard cap and keeps every round in `history`.

```python
# refine(TASK, scripted_writer) -> accepted True, rounds 2
def refine(task, writer, max_rounds=3):
    history, problems = [], []
    for rnd in range(1, max_rounds + 1):
        draft = writer(task, problems)  # the writer sees the last problems
        problems = critic(draft)
        history.append({"round": rnd, "draft": draft, "problems": problems})
        if not problems:
            return {"accepted": True, "rounds": rnd, "history": history}
    return {"accepted": False, "rounds": max_rounds, "history": history}
```

```bash
cd ai-engineering-in-motion
python3 -m pytest phases/11-ai-agents/03-many-agents-and-mcp -q
python3 phases/11-ai-agents/03-many-agents-and-mcp/code/main.py
```

## Use It

The MCP specification defines `tools/list` and `tools/call`, so any agent can use a server that follows it.

Sources: [MCP tools specification](https://modelcontextprotocol.io/specification/latest/server/tools), [JSON-RPC 2.0](https://www.jsonrpc.org/specification), [Model Context Protocol](https://modelcontextprotocol.io).

## Ship It

`outputs/skill-multi-agent-check.md` reviews a writer and critic setup and a tool server for round caps, error handling and clear tool descriptions.

## Exercises

1. How many problems does the critic find in "The Moon pulls the sea twice a day", and in "Every day the moon pulls the sea up twice"?
2. Which of the three replies comes back when `count_words` gets no text?
3. In `code/main.py`, change `max_rounds: int = 3` to `max_rounds: int = 1`. Is the scripted writer accepted?

<details><summary>Answers</summary>

1. None in the first: 8 words with Moon. Two in the second: 9 words, and "moon" with a small m does not match.
2. A result with isError true. The tool exists and starts, but fails because its text is missing.
3. No. The first draft has 2 problems, and no round is left to fix them.

Site mission: 3 rounds and False. The fact says "Moon's", so it breaks the new rule every time, and the writer has nothing else to offer.

</details>
