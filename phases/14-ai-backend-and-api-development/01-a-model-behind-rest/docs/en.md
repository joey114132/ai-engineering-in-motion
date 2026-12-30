# A Model Behind REST

> Wrap a model in a small web API, and learn which status code each mistake earns.

**Type:** Build   **Prerequisites:** A First Model Behind an API   **Time:** ~15 minutes

![Cover illustration for A Model Behind REST](../assets/cover.jpg)

*AI-generated illustration (Z-Image Turbo)*

## In Plain Words

A restaurant has a menu, a waiter and a kitchen. You never enter the kitchen. You order by name, and the waiter brings the dish or says why not.

A web API is that waiter for a model. A request names what you want and how. The reply either carries the answer or says what you got wrong, so the caller can fix it.

## Key Terms

- **Endpoint**: one address plus a method that a single handler answers, such as creating a prediction.
- **Request**: the message a caller sends, made of a method, a path and sometimes a body.
- **Status code**: a three-digit number in the reply. It says whether the request worked or who must fix it.
- **JSON**: plain text that holds named values, used for most request and reply bodies.
- **Validation**: checking that a body has the right shape before the model runs.

## The Problem

A model in a notebook is useless to a phone app. The app needs one stable address, and a clear reply for each mistake. What should those replies be?

## The Concept

Real AI products reach their models through APIs, so the status code is how every client learns what went wrong.

```text
the checks run in this order

request                      first "no"   code
GET /models                  path         404
DELETE /health               method       405
POST /predictions, not json  JSON         400
POST /predictions, {}        text field   422
POST /predictions, {"text":
  "fast and great"}          none         201

the toy model then scores the text
(positive - negative words) / all words
fast, great / 3 words: (2 - 0) / 3 = 0.667
above 0, so positive
```

[![Nine requests arriving one by one and getting status codes](../assets/clip.gif)](../assets/clip.mp4)

*Green codes worked. Orange codes need a fix.*

![One request travels through a router and a handler](../assets/diagram-request.gif)

*The request (blue) reaches the router (purple). The handler (yellow) checks it and answers (green).*

![The order of checks that decides the status code](../assets/diagram-codes.gif)

*A "no" ends in a red code. Only three yeses reach green.*

![Status codes received by the nine demo requests](../assets/fig-status-counts.gif)

*Four requests worked (green) and five did not (orange).*

<details><summary>The math (optional)</summary>

Status codes group by their first digit: 2xx worked, 4xx means the caller must change the request. The nine demo requests give two 200, two 201, one 400, two 404, one 405 and one 422.

</details>

## Build It

`handle` is a plain function from a method, a path and a body to a status and a reply. No network is needed to test it.

```python
# inside class Api
# handle("GET", "/health") -> 200, {"status": "ok"}
# handle("DELETE", "/health") -> 405, {"error": ..., "allow": "GET"}
def handle(self, method, path, body=b""):
    parts = path.strip("/").split("/")  # "/predictions/1" -> ["predictions", "1"]
    if parts == ["health"]:
        return self._only(method, "GET", lambda: (200, {"status": "ok"}))
    if parts == ["predictions"]:
        return self._only(method, "POST", lambda: self._create(body))
    if len(parts) == 2 and parts[0] == "predictions":
        return self._only(method, "GET", lambda: self._read(parts[1]))
    return 404, {"error": "no such path"}

# runs the action only if the method is the allowed one
@staticmethod
def _only(method, allowed, run):
    return run() if method == allowed else (405, {"error": "method not allowed", "allow": allowed})
```

A body that is not JSON earns 400. Valid JSON with the wrong shape earns 422. `make_server` puts the same `Api` behind a real socket with `http.server`.

```bash
cd ai-engineering-in-motion
python3 -m pytest phases/14-ai-backend-and-api-development/01-a-model-behind-rest -q
python3 phases/14-ai-backend-and-api-development/01-a-model-behind-rest/code/main.py
```

## Use It

FastAPI declares an endpoint with a decorator on a function and checks the body from type hints. Flask maps a URL to a function with a route decorator.

Sources: [FastAPI tutorial](https://fastapi.tiangolo.com/tutorial/),
[Flask quickstart](https://flask.palletsprojects.com/en/stable/quickstart/),
[MDN HTTP methods](https://developer.mozilla.org/en-US/docs/Web/HTTP/Reference/Methods),
[MDN 422 status](https://developer.mozilla.org/en-US/docs/Web/HTTP/Reference/Status/422).

## Ship It

`outputs/skill-design-a-model-endpoint.md` lists the endpoints, bodies and status codes before any code.

## Exercises

1. "good but slow and broken" has one positive and two negative words. What are its score and label?
2. The path `/predictions/` accepts only POST. Which code does `GET /predictions/` get?
3. In `code/main.py`, change `b"not json"` to `b'"hello"'`. That is valid JSON, but just a string. Which code comes back?

<details><summary>Answers</summary>

1. (1 - 2) / 5 = -0.2, so negative.
2. 405, and the reply names POST as the allowed method.
3. 422 instead of 400. The JSON can be read, but it has no `text` field, so its shape is wrong.

Site mission: 405 with allow GET. The path `/predictions/1` is known, but only GET is accepted there. To support DELETE you would add it to `handle`, with 404 for an id that does not exist. Then give new ids their own counter, because `len(self.items) + 1` can reuse a number that is still there.

</details>
