# A Chatbot

> Build a chat loop that owns its history, streams words, logs each turn, and remembers what trimming would forget.

**Type:** Build   **Prerequisites:** 17/01 Prompt Injection and Guardrails   **Time:** ~15 minutes

![Cover illustration for A Chatbot](../assets/cover.jpg)

*AI-generated illustration (Z-Image Turbo)*

## In Plain Words

A chatbot has no memory. Each time, your app hands the model a stack of the conversation so far, like giving a stranger the last pages of a diary before every question. Pages that do not fit are left out, so a fact on an old page is gone. Writing the fact on a sticky note you always hand over keeps it.

## Key Terms

- **Message history**: the list of earlier messages your app sends to the model with each new question.
- **System prompt**: standing instructions sent with every call, separate from the earlier messages.
- **Context window**: the most text a model can read in one call. Older messages are dropped to fit.
- **Streaming**: sending a reply to the screen word by word as it is generated.
- **Pinned fact**: a fact the app stores itself and adds to the system prompt on every call.

## The Problem

A user says their name in the first message. In the sixth turn they ask what it is. Your history limit has dropped that message. What does the bot answer, and how do you fix it?

## The Concept

The model keeps nothing between calls, so your code owns the history, the limit and the log.

```text
turn 4, limit 90 characters, newest first

message                    size  total
"Why is the sky blue?"      20     20  keep
"Short answer coming up."   23     43  keep
"What is a token?"          16     59  keep
"Noted."                     6     65  keep
"I like tea."               11     76  keep
"Noted."                     6     82  keep
"Hi, my name is Mina."      20    102  stop

102 is over 90, so 6 of 7 messages are sent
and the name is not one of them
```

[![Message blocks pile up and the window slides past the name](../assets/clip.gif)](../assets/clip.mp4)

*Blue is you, gray the bot, and the box what the model sees. By turn 6 the name is out.*

![One chat turn from history to log](../assets/diagram-chat-turn.gif)

*Your app keeps the history (yellow), trims it (purple), calls the model (blue) and logs (green).*

![Trimming forgets and pinning remembers](../assets/diagram-pin-fact.gif)

*Red: the name is trimmed away. Green: the pinned name survives.*

![Characters sent per turn against the limit](../assets/fig-history-window.gif)

*Orange turns no longer see the name. Dashed: the limit.*

<details><summary>The math (optional)</summary>

The six turns send 20, 37, 59, 82, 79 and 78 characters of history, keeping 1, 3, 5, 6, 4 and 5 messages. At turn 6 the bot answers "I do not know your name."

With the name pinned in the system prompt, turn 6 answers "Your name is Mina." The limit covers messages only. The system prompt goes on top.

</details>

## Build It

Keep the newest messages and stop at the limit. Then stream the reply word by word.

```python
# messages of 20, 6 and 11 characters, limit 20 -> the 6 and the 11
def trim_history(messages, max_chars):
    kept, total = [], 0
    for msg in reversed(messages):  # newest first
        total += len(msg["content"])
        if total > max_chars:
            break
        kept.append(msg)
    return list(reversed(kept))

# list(stream("Your name is Mina.")) -> ["Your ", "name ", "is ", "Mina."]
def stream(reply):
    for word in re.findall(r"\S+\s*", reply):
        yield word
```

`chat_turn` trims, calls the stand-in model, and writes one JSON log line with `kept`, `chars_in`, `system_chars`, `chars_out` and `latency_ms`.

```bash
cd ai-engineering-in-motion
python3 -m pytest phases/18-real-world-ai-projects/01-a-chatbot -q
python3 phases/18-real-world-ai-projects/01-a-chatbot/code/main.py
```

## Use It

Replace `fake_model` with a provider call. FastAPI can send `stream` as an SSE response.

Sources: [Claude streaming](https://docs.claude.com/en/docs/build-with-claude/streaming),
[OpenAI text guide](https://platform.openai.com/docs/guides/text),
[FastAPI StreamingResponse](https://fastapi.tiangolo.com/advanced/custom-response/).

## Ship It

`outputs/skill-chat-history-check.md` reviews a chat loop for trimming, pinned facts, streaming and logging.

## Exercises

1. The limit is 20 characters. The messages, oldest first, have 20, 6 and 11. Which are sent?
2. At turn 6 the 11 messages add up to 160 characters. What is the smallest `MAX_CHARS` that still sends the name?
3. The app pins a name only after "my name is". In `main.py`, change `"Hi, my name is Mina."` to `"Hi, call me Mina."`. What does the pinned bot answer now?

<details><summary>Answers</summary>

1. The 11 and the 6. They add to 17, and the 20 would make 37.
2. 160. The name is the oldest message, so all eleven have to fit.
3. "I do not know your name." Nothing matched "my name is", so nothing was pinned.

Site mission: turn 5. The run keeps 1, 3, 5, 7, 8 and 8 messages, and turn 5 holds 9.

</details>
