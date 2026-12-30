# Track and Version

> Log every training run and label each model by its exact bytes, so you can find and rebuild the best one.

**Type:** Build   **Prerequisites:** a training loop with gradient descent   **Time:** ~15 minutes

![Cover illustration for Track and Version](../assets/cover.jpg)

*AI-generated illustration (Z-Image Turbo)*

## In Plain Words

When you bake cakes and change the oven heat each time, remembering that the third one was best is not enough. Next week you cannot bake it again unless you wrote the heat next to each result.

Tracking is that notebook for model runs. Versioning is the label on each finished cake. The label is a fingerprint of the exact ingredients, so one changed pinch gives a new label.

## Key Terms

- **Run**: one training attempt with one set of settings.
- **Experiment tracking**: writing down, for every run, the settings, the data used and the scores it got.
- **Hash**: a short fingerprint computed from bytes. The same bytes always give the same hash, and any change gives another.
- **Model registry**: a list that gives each saved model a name and numbered versions.
- **Reproducible**: giving the same result when you rerun it with the same settings and data.

## The Problem

On Monday you try six learning rates and keep the best. On Friday a teammate asks which setting won and which data it used. Without a record nobody can answer, and a model file replaced under the same name looks like the old one.

## The Concept

A model is only useful if you can say which run made it and rebuild it.

```text
the log, one line per run
learning rate   final loss
0.02            1.216
0.05            0.410
0.1             0.097
0.3             0.01045
0.5             0.01032   lowest: the best run
1.2             3e11      blew up, logged too

the version comes from the bytes
save "weights-A" hash 7a2c... new,  version 1
save "weights-A" hash 7a2c... same, version 1
save "weights-a" hash 1761... new,  version 2
```

[![Six training runs drawn one after another, the best one turns orange](../assets/clip.gif)](../assets/clip.mp4)

*Blue is the run in training, gray the finished ones, orange the best.*

![Train, log, store, then pick the best run](../assets/diagram-run-log.gif)

*Each run (blue) logs one line (purple), so the best run (green) is a lookup.*

![Two weight files with different fingerprints become versions one and two](../assets/diagram-content-version.gif)

*One changed letter (yellow) gives a new fingerprint and version 2 (green).*

![Loss curves and final losses for six learning rates](../assets/fig-sweep.gif)

*Orange is the best run, learning rate (lr) 0.5. Lr 1.2 shoots up.*

<details><summary>The math (optional)</summary>

The model is `y = w*x + b` with loss `mean((w*x + b - y)^2)`. Gradient descent is stable only when `lr` is below `2 / λmax`, where `λmax` is the largest curvature of the loss.

For this data `λmax` is 2.10, so the limit is 0.95. At lr 0.9 the loss falls from 4.89 to 0.014. At lr 1.2 it ends near 3e11.

</details>

## Build It

One line of JSON per run, and the best run is a minimum over the lines.

```python
# log_run("runs.jsonl", {"lr": 0.5}, {"loss": 0.0103}, "<data hash>") adds one line
def log_run(path, params, metrics, data):
    with Path(path).open("a") as f:
        f.write(json.dumps({"params": params, "metrics": metrics, "data": data}) + "\n")

# losses 1.216, 0.0103, 3e11 -> the run with 0.0103
def best_run(path, metric="loss"):
    return min(read_runs(path), key=lambda r: r["metrics"][metric])
```

A version is the hash of the bytes. Identical bytes are not a new version.

```python
# inside class Registry
# add("clf", b"A") -> 1, add("clf", b"B") -> 2, add("clf", b"A") -> 1
def add(self, name, blob):
    versions = self.models.setdefault(name, [])
    h = digest(blob)
    if h not in versions:  # identical bytes are not a new version
        versions.append(h)
    return versions.index(h) + 1
```

```bash
cd ai-engineering-in-motion
python3 -m pytest phases/15-mlops-and-llmops/01-track-and-version -q
python3 phases/15-mlops-and-llmops/01-track-and-version/code/main.py
```

## Use It

MLflow tracking logs params and metrics per run, and DVC versions data and model files by hash.

Sources: [MLflow tracking](https://mlflow.org/docs/latest/ml/tracking/), [DVC get started](https://dvc.org/doc/start).

## Ship It

`outputs/skill-run-log-check.md` audits a project for missing run records and unversioned model files.

## Exercises

1. You save files A, B, A and C under one name. Which version does each save get?
2. A log holds accuracies 0.80, 0.91 and 0.85. Which does `best_run(path, "accuracy")` return, and what is wrong?
3. In `code/main.py`, change `rng.gauss(0, 0.1)` to `rng.gauss(0, 0.2)`. Which learning rate wins now, and is its loss higher or lower?

<details><summary>Answers</summary>

1. 1, 2, 1, 3. The second A has the same bytes, so it is still version 1.
2. The run with 0.80, the worst one. `best_run` takes the minimum, which is right for a loss and wrong for an accuracy.
3. Still 0.5, but its loss rises from 0.0103 to 0.0413. Noise is error that no line can remove.

Site mission: no. 0.9 ends at 0.0141, above 0.0103. It takes steps so large that it swings past the lowest point.

</details>
