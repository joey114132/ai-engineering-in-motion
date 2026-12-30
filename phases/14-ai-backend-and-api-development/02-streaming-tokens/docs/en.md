# Streaming Tokens

> Show a model's answer as it is written, and learn the two wire formats that carry it.

**Type:** Build   **Prerequisites:** A Model Behind REST   **Time:** ~15 minutes

![Cover illustration for Streaming Tokens](../assets/cover.jpg)

*AI-generated illustration (Z-Image Turbo)*

## In Plain Words

A chef can hold a whole meal until it is ready, or send each dish out as it finishes. The meal takes the same time, but the diner starts eating sooner.

A model writes its answer one small piece at a time. Streaming sends each piece the moment it exists, so reading starts almost at once.

## Key Terms

- **Token**: one small piece of text that a model produces at a time, often a word or part of one.
- **First-token wait**: the time until the reader sees the first piece of the answer.
- **Server-Sent Events**: a one-way stream of text events from a server to a browser over an ordinary web request.
- **WebSocket**: a connection that stays open so both sides can send messages at any moment.
- **Frame**: one message on a WebSocket, with a small header that says its type and length.

## The Problem

A long answer takes seconds. A page that waits for the last token shows a blank box. How does the server send pieces as they appear, and how does the browser rebuild pieces the network cuts?

## The Concept

Most chat products stream their answers, so the first-token wait, not the total time, is what a user feels.

```text
0.3 s before the first token
0.05 s for each token, 20 tokens

first text when streaming:
0.3 + 0.05 = 0.35 s
whole answer:
0.3 + 20 x 0.05 = 1.30 s
0.35 / 1.30 = 27% of the wait

the network cuts the stream inside " cat"
chunk 1  "data: The\n\ndata:  ca"
         out: "The"    kept: "data:  ca"
chunk 2  "t\n\n"
         out: " cat"   kept: nothing
```

[![The same answer shown all at once or token by token](../assets/clip.gif)](../assets/clip.mp4)

*The orange box waits. The blue box shows each token as it comes.*

![A token travels from the model to the screen as a server-sent event](../assets/diagram-sse.gif)

*The server (purple) ends each event with a blank line, so the browser (yellow) knows it is complete.*

![The WebSocket handshake](../assets/diagram-handshake.gif)

*The client (blue) sends a key, the server (purple) returns its hash, then both send frames (green).*

![Seconds until the reader sees text, with and without streaming](../assets/fig-first-token-wait.gif)

*Waiting (orange) grows with the answer. Streaming (blue) stays at 0.35 s.*

<details><summary>The math (optional)</summary>

With n tokens, the first one appears at 0.3 + 0.05 = 0.35 s, and the whole answer exists at 0.3 + 0.05 n. For n = 100 that is 5.30 s, while the first token still appears at 0.35 s.

</details>

## Build It

An event is `data: ` plus the text and a blank line. The parser keeps a buffer, so a cut only delays an event.

```python
# sse(["The", " cat"]) -> b"data: The\n\ndata:  cat\n\n"
def sse(tokens):
    return b"".join(("".join(f"data: {line}\n" for line in t.split("\n")) + "\n").encode() for t in tokens)

# list(parse_sse([b"data: The\n\ndata:  ca", b"t\n\n"])) -> ["The", " cat"]
def parse_sse(chunks):
    buf = b""
    for chunk in chunks:
        buf += chunk
        while b"\n\n" in buf:                   # a blank line: one event is complete
            event, buf = buf.split(b"\n\n", 1)  # keep the rest for later
            lines = [ln.decode()[5:] for ln in event.split(b"\n") if ln.startswith(b"data:")]
            yield "\n".join(s[1:] if s.startswith(" ") else s for s in lines)
```

The WebSocket accept key is a hash of the client's key plus a fixed string. A short text frame is two header bytes and the text.

```bash
cd ai-engineering-in-motion
python3 -m pytest phases/14-ai-backend-and-api-development/02-streaming-tokens -q
python3 phases/14-ai-backend-and-api-development/02-streaming-tokens/code/main.py
```

## Use It

Browsers read Server-Sent Events (`text/event-stream`) with `EventSource`. FastAPI has WebSocket endpoints and a `StreamingResponse`.

Sources: [MDN server-sent events](https://developer.mozilla.org/en-US/docs/Web/API/Server-sent_events/Using_server-sent_events),
[RFC 6455](https://www.rfc-editor.org/rfc/rfc6455),
[FastAPI WebSockets](https://fastapi.tiangolo.com/advanced/websockets/),
[FastAPI custom responses](https://fastapi.tiangolo.com/advanced/custom-response/).

## Ship It

`outputs/skill-pick-a-streaming-transport.md` chooses between Server-Sent Events and a WebSocket and lists what to test.

## Exercises

1. A model needs 0.2 s before the first token and 0.02 s per token. When does a 50-token answer start, and when is it complete?
2. `parse_sse` gets `data: Hi`, two newlines, then `data: yo`, and the stream ends. Which tokens come out?
3. Which transport fits a live price ticker, and which a call?

<details><summary>Answers</summary>

1. First text at 0.2 + 0.02 = 0.22 s. Complete at 0.2 + 50 x 0.02 = 1.20 s.
2. Only "Hi". No blank line follows "yo", so it stays in the buffer.
3. Server-Sent Events for the ticker, because only the server talks. A WebSocket for the call, because both sides send at any moment.

Site mission: 0.3 + 0.1 = 0.40 s and 0.3 + 20 x 0.1 = 2.30 s. The whole answer takes 1 s longer, but the reader starts only 0.05 s later.

</details>
