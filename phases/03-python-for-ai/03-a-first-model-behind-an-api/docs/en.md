# A First Model Behind an API

> Train a small model, save it, and wrap it in an interface that checks each request before answering.

**Type:** Build   **Prerequisites:** Gradients and Descent, Arrays That Think in Bulk   **Time:** ~20 minutes

![Cover illustration for A First Model Behind an API](../assets/cover.jpg)

*AI-generated illustration (Z-Image Turbo)*

## In Plain Words

A model on your laptop helps nobody until others can ask it questions. Picture a restaurant counter. A customer hands in an order form, the counter checks it, the kitchen cooks, and a dish comes back.

A badly filled form is handed straight back with a note saying what is wrong. It never reaches the kitchen.

## Key Terms

- **Client and server**: the client is the program that asks; the server is the program that keeps running and answers.
- **Request**: a message a client sends to ask the model for something.
- **Response**: the message sent back, holding the answer or an error.
- **API**: the agreed way programs send requests to a service and get responses back.
- **Validation**: checking that a request has every field, of the right type and range, before using it.
- **Status code**: a number in the response that says how it went, such as 200 for success and 422 for a problem with the input.

## The Problem

You trained a spam model. A mail app sends it each email's link and exclamation counts. What if a field is missing or holds text?

## The Concept

The model multiplies each count by a **weight**, adds a third number, and squeezes the total to between 0 and 1: the spam probability. From 0.5 up, the label is spam. Training finds those three numbers from eight practice emails. From all zeros, every email gets 0.5 and the loss (how wrong the guesses are) is 0.693.

```text
links 5, exclaims 1
total    = 1.84*5 + 1.18*1 - 6.11 = 4.27
squeezed = 0.986  ->  spam

links 0, exclaims 0
total    = 0 + 0 - 6.11 = -6.11
squeezed = 0.002  ->  ok
```

[![Three requests passing the checks, two replied to and one stopped](../assets/clip.gif)](../assets/clip.mp4)

*Request 3 lacks a field: 422.*

Sample replies:

```text
links 5, exclaims 1  -> 200, 0.9863, spam
links 5              -> 422, missing field: exclaims
links "five"         -> 422, links must be a number
links true           -> 422, links must be a number
```

![One request from start to finish](../assets/diagram-request-path.gif)

*Bad input stops at the check.*

![Train once and serve many times](../assets/diagram-train-once.gif)

*Train once, save, load once.*

![Training loss and the served probability curve](../assets/fig-train-and-serve.gif)

*Loss falls from 0.69 to 0.01. More links, more spam.*

<details><summary>The math (optional)</summary>

The model computes p = σ(w·x + b), where σ(z) = 1 / (1 + e⁻ᶻ). Its loss is the average of −[y ln p + (1 − y) ln(1 − p)].

- x: the two counts. w: their weights. b: the third number.
- σ: the squeeze into 0 to 1. e: a fixed number, about 2.718.
- y: the true answer, 1 for spam. ln: the natural logarithm.

With zero weights every p is 0.5, so the start loss is ln 2 = 0.693. The slope for w is the average of (p − y)·x, and the tests check it against a numerical slope.

</details>

## Build It

`train` finds the numbers, `save` and `load` store them as JSON (text holding named values), `handle` is the API.

```python
def train(X, Y, lr: float = 0.5, steps: int = 500) -> dict:
    w, b = np.zeros(X.shape[1]), 0.0
    for _ in range(steps):
        gw, gb = grad(w, b, X, Y)
        w, b = w - lr * gw, b - lr * gb
    return {"w": w.tolist(), "b": b}

def save(model): return json.dumps(model)
def load(text): return json.loads(text)

def predict(model, x):  # np.dot: multiply matching numbers, then add
    return float(sigmoid(np.dot(model["w"], x) + model["b"]))

# the checks inside parse(body)
for f in FIELDS:
    v = body.get(f)
    if v is None:
        raise ValueError(f"missing field: {f}")
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ValueError(f"{f} must be a number")
    if not math.isfinite(v) or v < 0:
        raise ValueError(f"{f} must be zero or more")
    out.append(float(v))

def handle(model, body):
    try:
        x = parse(body)
    except ValueError as e:
        return 422, {"error": str(e)}
    p = predict(model, x)
    return 200, {"spam_probability": round(p, 4), "label": "spam" if p >= 0.5 else "ok"}
```

`true` is rejected: Python would count it as 1. Load the model once at server start, since requests only read the weights.

```bash
cd ai-engineering-roadmap-guide
python3 -m pytest phases/03-python-for-ai/03-a-first-model-behind-an-api -q
python3 phases/03-python-for-ai/03-a-first-model-behind-an-api/code/main.py
```

## Use It

FastAPI puts your function on the web. Skip installing it. `@app.post("/predict")` runs `route` for requests to `/predict`.

```python
@app.post("/predict")
def route(body: dict):
    status, out = handle(MODEL, body)
    return JSONResponse(out, status_code=status)
```

Sources: [FastAPI first steps](https://fastapi.tiangolo.com/tutorial/first-steps/),
[FastAPI testing](https://fastapi.tiangolo.com/tutorial/testing/).

## Ship It

`outputs/skill-model-api-checklist.md` reviews input checks, clear errors and safe loading.

## Exercises

1. Add `{"links": 2, "exclaims": 2}` to the bodies at the end of `code/main.py`. Which side of 0.5?
2. Add a limit of 100 for each field and write the test first.
3. Train with `steps=50` and compare the reply for 5 links and 1 exclamation mark with the full model.

First test for exercise 2, in `code/tests`. It fails when the part after `assert` is false:

```python
def test_too_many_links():
    assert m.handle(MODEL, {"links": 101, "exclaims": 0})[0] == 422
```
