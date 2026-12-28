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
1.84 x 5 = 9.20
1.18 x 1 = 1.18
total: 9.20 + 1.18 - 6.11 = 4.27
squeezed: 0.986  -> spam

links 0, exclaims 0
total: 0 + 0 - 6.11 = -6.11
squeezed: 0.002  -> ok

a total of 0 squeezes to exactly 0.5
```

[![Three requests passing the checks, two replied to and one stopped](../assets/clip.gif)](../assets/clip.mp4)

*Green is a 200 reply. Request 3 lacks a field: 422 (orange).*

Sample replies:

```text
links 5, exclaims 1  -> 200, 0.9863, spam
links 5              -> 422, missing field: exclaims
links "five"         -> 422, links must be a number
links true           -> 422, links must be a number
```

![One request from start to finish](../assets/diagram-request-path.gif)

*Bad input stops at the check (red).*

![Train once and serve many times](../assets/diagram-train-once.gif)

*Train (purple), save (yellow), load once (green).*

![Training loss and the served probability curve](../assets/fig-train-and-serve.gif)

*Loss (blue) falls from 0.69 to 0.01. More links, more spam (orange).*

<details><summary>The math (optional)</summary>

The model computes p = σ(w·x + b), where σ(z) = 1 / (1 + e⁻ᶻ). Its loss is the average of −[y ln p + (1 − y) ln(1 − p)].

- x: the two counts. w: their weights. b: the third number.
- σ: the squeeze into 0 to 1. e: a fixed number, about 2.718.
- y: the true answer, 1 for spam. ln: the natural logarithm.

With zero weights every p is 0.5, so the start loss is ln 2 = 0.693.

</details>

## Build It

`train` finds the numbers, `save` and `load` store them as JSON (text holding named values), `handle` is the API.

```python
def train(X, Y, lr: float = 0.5, steps: int = 500) -> dict:
    # 8 practice emails -> {"w": [1.84, 1.18], "b": -6.11}
    w, b = np.zeros(X.shape[1]), 0.0
    for _ in range(steps):
        gw, gb = grad(w, b, X, Y)
        w, b = w - lr * gw, b - lr * gb
    return {"w": w.tolist(), "b": b}

def save(model): return json.dumps(model)
def load(text): return json.loads(text)

def predict(model, x):  # [5, 1] -> 0.986; np.dot: multiply matching numbers, then add
    return float(sigmoid(np.dot(model["w"], x) + model["b"]))

# the checks inside parse(body): {"links": 5, "exclaims": 1} -> [5.0, 1.0]
for f in FIELDS:
    v = body.get(f)
    if v is None:
        raise ValueError(f"missing field: {f}")
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ValueError(f"{f} must be a number")
    if not math.isfinite(v) or v < 0:
        raise ValueError(f"{f} must be zero or more")
    out.append(float(v))

def handle(model, body):  # {"links": 5} -> 422, {"error": "missing field: exclaims"}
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

1. By hand, find the total for 2 links and 2 exclamation marks. Spam or ok?
2. Follow the checks in `parse` with `{"links": -1, "exclaims": 0}`. What comes back?
3. In `code/main.py`, change `steps: int = 500` to `steps: int = 50`. How does the reply for 5 links and 1 exclamation mark change?

<details><summary>Answers</summary>

1. 3.68 + 2.36 - 6.11 = -0.07. Just below 0, so the probability is 0.48, just below 0.5: ok.
2. 422, links must be zero or more.
3. From 0.9863 to 0.9423. Still spam, but less sure.

Site mission: before `out.append(float(v))` in `parse`, add `if v > 100: raise ValueError(f"{f} must be at most 100")`. The reply is then 422.

</details>
