# Gate Every Release

> Score every new model against the one in production on the same examples, and block it when it gets worse anywhere that matters.

**Type:** Build   **Prerequisites:** accuracy and a train/test split   **Time:** ~15 minutes

![Cover illustration for Gate Every Release](../assets/cover.jpg)

*AI-generated illustration (Z-Image Turbo)*

## In Plain Words

A school cafeteria tests a new cook before the old one leaves. Both make the same dishes, and a teacher scores all of them and the allergy-free ones separately. A cook with a higher average who ruins the allergy-free dishes is turned away, because the students who depend on those dishes would be hurt.

A release gate is that taste test, run by the computer before every deploy.

## Key Terms

- **Golden set**: a fixed set of labelled examples used to score every model the same way.
- **Baseline**: the model now in production. A candidate that scores clearly worse is blocked.
- **Slice**: a group of examples that share a trait, such as rare inputs, scored on its own.
- **Release gate**: a check that blocks a release when a candidate scores worse than the baseline.
- **CI**: a server that runs checks automatically whenever the code or model changes.

## The Problem

A new model averages better than the old one, so you deploy it on Friday. The few rare inputs it now gets wrong are the ones that matter most to some users. The average hid it, and nobody looked at the rare slice before the release.

## The Concept

A gate turns "looks better" into a rule that runs before every deploy.

```text
right answers on the same 400 examples

            common      rare      overall
baseline    256 of 320  59 of 80  315 of 400
candidate   268 of 320  50 of 80  318 of 400

overall: 0.7875 to 0.795, up 0.0075
rare:    0.7375 to 0.625, down 0.1125

allowed drop: 0.01 overall, 0.03 per slice
0.1125 is more than 0.03, so BLOCKED
```

[![Three candidates are scored on three bar groups against baseline lines and get PASS or BLOCKED](../assets/clip.gif)](../assets/clip.mp4)

*Dashed lines are the baseline. Orange bars fell below it, so the candidate is blocked.*

![A candidate and the golden set reach the gate, which passes or blocks](../assets/diagram-release-gate.gif)

*The gate (purple) passes a candidate (green) or blocks it with exit code 1 (red).*

![A higher overall score beside a rare-slice score that fell](../assets/diagram-average-hides-slice.gif)

*Overall (green) rose while the rare slice (red) fell.*

![Accuracy of the baseline and three candidates, overall and by slice](../assets/fig-scores-by-group.gif)

*Gray is the baseline. Only the green candidate beats it in every group.*

<details><summary>The math (optional)</summary>

One example moves the overall score by 0.0025 and the rare score by 0.0125. Both are under the allowed drops, so a single flipped example never blocks.

The candidate in the box fixes 40 examples and breaks 37, so overall rises by 3 / 400.

</details>

## Build It

The gate compares the same rows for the baseline and the candidate, then lists every rule it breaks.

```python
# gate(BASELINE, better_on_both, rows) -> []          nothing broken
# gate(BASELINE, tuned_for_majority, rows)
#   -> ["rare 0.6250 is below baseline 0.7375"]
def gate(base, cand, rows, tol=0.01, slice_tol=0.03):
    b, c = scores(base, rows), scores(cand, rows)
    fails = [f"overall {c['overall']:.4f} is below baseline {b['overall']:.4f}"] if c["overall"] < b["overall"] - tol else []
    return fails + [f"{s} {c[s]:.4f} is below baseline {b[s]:.4f}" for s in SLICES if c[s] < b[s] - slice_tol]
```

CI only needs an exit code. Zero lets the pipeline go on.

```python
# prints PASS and returns 0, or prints BLOCKED and returns 1
def run_ci(base, cand, rows):
    fails = gate(base, cand, rows)
    print("PASS" if not fails else "BLOCKED: " + "; ".join(fails))
    return 1 if fails else 0
```

```bash
cd ai-engineering-in-motion
python3 -m pytest phases/15-mlops-and-llmops/03-gate-every-release -q
python3 phases/15-mlops-and-llmops/03-gate-every-release/code/main.py
```

## Use It

A GitHub Actions workflow runs a script like `main.py` on every pull request, and a failing exit code stops the merge.

Sources: [GitHub Actions docs](https://docs.github.com/en/actions),
[Google Cloud, MLOps pipelines](https://cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning).

## Ship It

`outputs/skill-release-gate-check.md` reviews a pipeline for missing baselines, slices and blocking rules.

## Exercises

1. A slice has 50 examples. The baseline gets 40 right, the candidate 38. Does the gate block it?
2. In `code/main.py`, change `slice_tol: float = 0.03` to `slice_tol: float = 0.15`. Which candidate now gets through?
3. A candidate fixes 10 examples and breaks 4, out of 200. How much does its overall accuracy change?

<details><summary>Answers</summary>

1. Yes. 40 / 50 = 0.80 and 38 / 50 = 0.76, a drop of 0.04, more than 0.03.
2. The one tuned for the majority, because its drop of 0.1125 is now allowed. The over-tuned one is still blocked by its overall score.
3. It rises by (10 - 4) / 200 = 0.03.

Site mission: it passes, with overall 0.830, common 0.825 and rare 0.850. All three are above the baseline.

</details>
