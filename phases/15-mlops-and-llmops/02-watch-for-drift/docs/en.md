# Watch for Drift

> Compare live inputs to training inputs and raise an alert before the answers quietly get worse.

**Type:** Build   **Prerequisites:** probability basics, a model behind an API   **Time:** ~15 minutes

![Cover illustration for Watch for Drift](../assets/cover.jpg)

*AI-generated illustration (Z-Image Turbo)*

## In Plain Words

A chef tunes a soup on summer tomatoes. In winter the tomatoes taste different, but the recipe stays, so every bowl drifts off.

Monitoring is tasting each delivery crate and comparing it with the summer ones. A model has the same weakness. When its inputs move away from its training data, its answers slip, and true answers come too late to warn you.

## Key Terms

- **Drift**: a change in what the model receives compared with what it was trained on.
- **Reference data**: a sample from training time that live requests are compared against.
- **PSI**: a score for how far one distribution moved from another. Zero means identical, and bigger means further apart.
- **Alert threshold**: the score above which the monitor raises an alarm.
- **Span**: one timed step of a request, such as "predict", saved with its duration.

## The Problem

Your model serves requests all day, and nobody checks the numbers it receives. One week a sensor starts to read too high, and the error grows. The service still answers, so no error fires.

## The Concept

A monitor turns "the inputs moved" into one number per window of requests.

```text
training: half the values low, half high
live 1:   30% low, 70% high
live 2:   20% low, 80% high

PSI adds (live - training)
         x ln(live / training) for each part

live 1:  -0.2 x ln(0.3 / 0.5) = 0.102
         +0.2 x ln(0.7 / 0.5) = 0.067
         total 0.169, below 0.2: quiet

live 2:  -0.3 x ln(0.2 / 0.5) = 0.275
         +0.3 x ln(0.8 / 0.5) = 0.141
         total 0.416, above 0.2: ALERT
```

[![A live histogram slides right of the training histogram while PSI bars pass the line](../assets/clip.gif)](../assets/clip.mp4)

*The gray line is training data, blue is live data. Bars past the dashed line turn orange.*

![Training data and live windows feed PSI, which feeds an alert](../assets/diagram-drift-flow.gif)

*Each live window (yellow) meets the training data (blue). A large PSI (purple) raises an alert (red).*

![A request leads to a quick input check and a slow accuracy check](../assets/diagram-input-first.gif)

*The input check (green) runs now. The accuracy check (gray) must wait.*

![PSI bars by window and training against live histograms](../assets/fig-psi-by-window.gif)

*Orange bars are alerts. Right: training (black outline), window 0 (blue), window 11 (orange).*

<details><summary>The math (optional)</summary>

The lesson cuts the reference into 10 bins with equal counts. With `p` the reference share and `q` the live share per bin, `PSI = sum((q - p) * ln(q / p))`. No term is ever negative.

Window 5 has a mean shift of 0.3 and PSI 0.12. Window 6 has 0.6 and PSI 0.47, over the 0.2 threshold.

</details>

## Build It

PSI bins both samples by the reference's deciles. Values past the edges land in the outer bins, and a floor stops an empty bin from breaking the log.

```python
# ref: 50 zeros and 50 ones, live: 20 zeros and 80 ones
# psi(ref, live, bins=2) -> 0.416
def psi(ref, live, bins=10):
    s = sorted(ref)
    cuts = [s[len(s) * i // bins] for i in range(1, bins)]

    def shares(xs):
        counts = [0] * bins
        for x in xs:
            counts[bisect.bisect(cuts, x)] += 1
        return [max(c / len(xs), 1e-4) for c in counts]  # never exactly 0

    return sum((q - p) * math.log(q / p) for p, q in zip(shares(ref), shares(live)))
```

A span times one step and logs it even when the step fails.

```python
# with span(log, "psi"): psi(ref, live)
# log -> [{"span": "psi", "ms": 0.6}]
@contextmanager
def span(log, name):
    t = time.perf_counter()
    try:
        yield
    finally:
        log.append({"span": name, "ms": (time.perf_counter() - t) * 1000})
```

```bash
cd ai-engineering-in-motion
python3 -m pytest phases/15-mlops-and-llmops/02-watch-for-drift -q
python3 phases/15-mlops-and-llmops/02-watch-for-drift/code/main.py
```

## Use It

Evidently builds drift reports from a reference and a live table, and OpenTelemetry records spans in production.

Sources: [Evidently docs](https://docs.evidentlyai.com/), [OpenTelemetry docs](https://opentelemetry.io/docs/).

## Ship It

`outputs/skill-drift-watch-check.md` reviews a service for missing input monitors, alert thresholds and request timing.

## Exercises

1. Training is half low, half high. Live is 10% low, 90% high. With ln(0.2) = -1.609 and ln(1.8) = 0.588, what is the PSI?
2. In `code/main.py`, change `step: float = 0.3` to `step: float = 0.15`. Which window alerts first?
3. Change it to `step: float = 0` and change `* step, 1)` to `* step, 2)`. Only the spread doubles. Is it noticed?

<details><summary>Answers</summary>

1. -0.4 x -1.609 + 0.4 x 0.588 = 0.644 + 0.235 = 0.879.
2. Window 8, with PSI 0.348. A slower drift is found later: window 7 reaches only 0.184.
3. Yes. Every window alerts, with PSI from 0.42 to 0.66, although the mean never moves. PSI compares shapes, not averages.

Site mission: window 7, with PSI 0.673. Window 6 has 0.473, now under the line. A higher threshold means fewer false alarms but a later warning.

</details>
