# Sizing for the Cloud

> Pick how many machines to rent for a day of changing traffic, and see what each way of buying them costs and drops.

**Type:** Build   **Prerequisites:** a model behind an API, the idea of a server   **Time:** ~15 minutes

![Cover illustration for Sizing for the Cloud](../assets/cover.jpg)

*AI-generated illustration (Z-Image Turbo)*

## In Plain Words

A pizza shop needs more ovens at lunch than at midnight. It can lease ovens for the whole year, which is cheap per hour but paid even when idle, or rent them by the hour, which costs more per hour but only when used.

The sensible mix is to lease the ovens that never rest and rent extra ones for the rush.

## Key Terms

- **Instance**: one rented virtual machine that serves requests.
- **On demand**: paying by the hour, only while an instance runs.
- **Reserved**: a lower hourly price in return for paying for every hour of the day.
- **Autoscaling**: starting and stopping instances as the load changes.
- **Headroom**: extra capacity kept above the measured load.

## The Problem

Traffic is 100 requests a second at night and 500 at noon, and one instance serves 50. Sizing for noon wastes money all night. Sizing for the average drops half of noon's requests.

## The Concept

Follow the load, and reserve only the part that never goes away.

```text
one instance serves 50 requests a second
count = last hour's load x 1.2 / 50, round up

hour  load  count               serves  missed
6     100   100 x 1.2 / 50 = 3  150     0
7     204   100 x 1.2 / 50 = 3  150     54
8     300   204 x 1.2 / 50 = 5  250     50
9     383   300 x 1.2 / 50 = 8  400     0

the bill for one day
always 10:   10 x 24 x 1.0          = 240
average 5:   5 x 24 x 1.0           = 120
follow load: 143 hours x 1.0        = 143
reserve 2:   2 x 24 x 0.6           = 28.8
             + (143 - 48) x 1.0     = 95
             together               = 123.8
```

[![Capacity follows the demand curve one hour late while peak sizing stays flat](../assets/clip.gif)](../assets/clip.mp4)

*Black is the load, blue the capacity one hour behind. Orange shading is missed.*

![An autoscaler reads last hour's load, adds headroom and sets the instance count](../assets/diagram-autoscaler.gif)

*Last hour's load (yellow) plus headroom (purple) sets the count (blue), so fast rises are missed.*

![On-demand instances cover the peak and reserved instances cover the always-on base](../assets/diagram-reserved-plus-burst.gif)

*Reserve (green) what is busy over 60 percent of the day. Rent the rest (yellow).*

![Cost and dropped requests per strategy, and the point where reserved beats on demand](../assets/fig-cost-and-breakeven.gif)

*Left: average sizing (gray) drops 27.2 percent. Right: reserved (green) wins past 60 percent.*

<details><summary>The math (optional)</summary>

The toy prices are 1.0 per hour on demand and 0.6 reserved. A reserved instance beats hourly rent when `24 × 0.6 < 24 × u`, which means a busy share `u` above `0.6`.

</details>

## Build It

The scaler sizes each hour from the previous hour's load with 20 percent headroom. The reserved instances run all day at the lower price.

```python
CAP = 50
ON_DEMAND, RESERVED = 1.0, 0.6

# need(100, 1.2) -> 3, need(300, 1.2) -> 8
def need(rps, headroom=1.0):
    return math.ceil(rps * headroom / CAP)

# d is the load in each of the 24 hours, counts the instances running
def run(d, counts, reserved=0):
    cost = reserved * 24 * RESERVED + sum(max(0, n - reserved) * ON_DEMAND for n in counts)
    dropped = sum(max(0, x - n * CAP) for x, n in zip(d, counts))
    return {"cost": cost, "dropped": dropped, "share": dropped / sum(d)}

# autoscale(demand())["cost"] -> 143.0, with reserved=2 -> 123.8
def autoscale(d, headroom=1.2, reserved=0):
    counts = [max(reserved, need(d[h - 1], headroom)) for h in range(24)]
    return run(d, counts, reserved) | {"counts": counts}
```

Both autoscaling plans drop 1.9 percent. Reserving 2 is not the cheapest (exercise 3).

```bash
cd ai-engineering-in-motion
python3 -m pytest phases/16-ai-infrastructure-and-deployment/03-sizing-for-the-cloud -q
python3 phases/16-ai-infrastructure-and-deployment/03-sizing-for-the-cloud/code/main.py
```

## Use It

AWS, Azure and Google Cloud sell both ways and offer an autoscaler. Put real prices into `ON_DEMAND` and `RESERVED` and rerun.

Sources: [AWS EC2 Auto Scaling](https://docs.aws.amazon.com/autoscaling/ec2/userguide/what-is-amazon-ec2-auto-scaling.html),
[AWS EC2 pricing](https://aws.amazon.com/ec2/pricing/),
[Google Cloud compute pricing](https://cloud.google.com/compute/all-pricing),
[Azure pricing](https://azure.microsoft.com/en-us/pricing/).

## Ship It

`outputs/skill-cloud-sizing-check.md` sizes a service for its load curve and compares the ways to pay.

## Exercises

1. An instance is busy 18 of 24 hours. What does it cost on demand, and reserved?
2. In `code/main.py`, change `headroom: float = 1.2` to `headroom: float = 1.5`. What changes?
3. The scaler keeps 3 running all night. Change `reserved=need(min(d))` to `reserved=3`, then `reserved=4`. Which is cheaper?

<details><summary>Answers</summary>

1. On demand 18 x 1.0 = 18. Reserved 24 x 0.6 = 14.4, so reserve it: 18 / 24 is 75 percent of the day.
2. Autoscale costs 168, not 143, and drops 1.0%, not 1.9%. More headroom buys fewer missed requests.
3. Reserving 3, at 114.2. Reserving 4 costs 117.6, because the fourth is idle at night, but it drops only 1.0%.

Site mission: it still helps, but little: 138.2 instead of 143. These 2 run all 24 hours, more than the new break-even of 90 percent.

</details>
