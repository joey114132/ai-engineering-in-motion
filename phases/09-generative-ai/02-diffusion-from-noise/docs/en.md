# Diffusion from Noise

> See how a model that only removes a little noise at a time can still create something new.

**Type:** Build   **Prerequisites:** probability, normal distribution   **Time:** ~20 minutes

![Cover illustration for Diffusion from Noise](../assets/cover.jpg)

*AI-generated illustration (Z-Image Turbo)*

## In Plain Words

Imagine a photo slowly dissolving into TV static, one tiny step at a time. A diffusion model learns to play that film backward.

You start from pure static and clean it a little each step. After many small steps a new picture appears, because every cleaning step nudges the static toward things the model has seen.

## Key Terms

- **Noise schedule**: the list of how much random noise is added at each step.
- **Forward process**: adding noise by the schedule until almost nothing of the original is left.
- **Denoiser**: a model that guesses which part of a noisy input is noise.
- **Reverse process**: starting from pure noise and removing a little of it at every step with the denoiser, which creates a new sample.

## The Problem

Making a picture in one shot is hard, because the model must get every detail right at once. Is there an easier way to turn nothing into something?

## The Concept

Training adds noise to real data and asks the denoiser to find it. Creating runs the film backward.

```text
one number, x0 = 2, jump to step 30
signal weight 0.56, noise weight 0.83
the noise drawn is 0.5

add it:   0.56 x 2 + 0.83 x 0.5
        = 1.12 + 0.415 = 1.535

undo it, if the noise is known:
(1.535 - 0.83 x 0.5) / 0.56
        = 1.12 / 0.56 = 2

signal weight after step 1:    0.999
after step 30:                 0.56
after step 60:                 0.09
```

[![Dots at two values blur into noise, then gather back into two groups](../assets/clip.gif)](../assets/clip.mp4)

*Orange dots spread as noise is added. Blue dots gather on the two data points (dotted lines) as it is removed.*

![Add noise to train, remove noise to create](../assets/diagram-noise-chain.gif)

*Data (blue) turns into noise (red). The denoiser (purple) guesses it, and each step removes a bit (green).*

![One jump to any noise level](../assets/diagram-noise-jump.gif)

*One formula mixes signal (blue) and noise (red) for any step.*

![Signal fades while noise grows, and samples land on two points](../assets/fig-signal-and-samples.gif)

*Left: signal (blue) fades as noise (orange) grows. Right: noise (gray) ends on the two data points (blue).*

<details><summary>The math (optional)</summary>

With `alpha_bar` the running product of `1 - beta`, one jump gives `x_t = sqrt(alpha_bar) * x0 + sqrt(1 - alpha_bar) * eps`. The two weights squared add up to 1.

If `eps` is known, `x0 = (x_t - sqrt(1 - alpha_bar) * eps) / sqrt(alpha_bar)`, so training teaches the denoiser to guess `eps`.

Here the guess is exact because the data has just two points, and the toy can only return to those. A real model learns the guess with a neural network and, trained on many pictures, can land somewhere new.

</details>

## Build It

The jump formula and one reverse step are each a line of numpy.

```python
# t counts from 0, so t = 29 is step 30
# q_sample(2, 29, 0.5) -> 1.535
def q_sample(x0, t, eps):
    return np.sqrt(ALPHA_BARS[t]) * x0 + np.sqrt(1 - ALPHA_BARS[t]) * eps

# sample(2000)[-1] -> 2,000 numbers, each 2 or -2
def sample(n, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)          # pure noise
    path = [x]
    for t in range(T - 1, -1, -1):  # from the last step back to the first
        x = reverse_step(x, t, rng)
        path.append(x)
    return np.array(path)  # row 0 is the noise, the last row the finished samples
```

`reverse_step` removes one step of noise using the noise guess, then adds a little fresh randomness.

```bash
cd ai-engineering-in-motion
python3 -m pytest phases/09-generative-ai/02-diffusion-from-noise -q
python3 phases/09-generative-ai/02-diffusion-from-noise/code/main.py
```

## Use It

The Diffusers library packages the same loop as pipelines with a scheduler. Match its schedulers' `beta` and `alpha_bar` to this lesson.

![Six frames of one real denoising run, from colored static to a mountain lake](../assets/real-denoise.jpg)

*A real Z-Image Turbo run after steps 1, 2, 3, 4, 6 and 8 of 8 (AI-generated).*

Sources: [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239),
[Diffusers schedulers](https://huggingface.co/docs/diffusers/api/schedulers/overview),
[Z-Image Turbo](https://huggingface.co/Comfy-Org/z_image_turbo).

## Ship It

`outputs/skill-diffusion-check.md` helps you explain and sanity-check a diffusion setup.

## Exercises

1. Jump x0 = -2 to step 30 with noise 1. What is the noisy value? Then undo it.
2. In `code/main.py`, change `0.15, T` to `0.3, T`. Predict whether more or less signal is left at step 30, then run it.
3. Change `MODE = 2.0` to `MODE = 3.0`. Where do the samples land?

<details><summary>Answers</summary>

1. 0.56 x (-2) + 0.83 x 1 = -0.29. Undo: (-0.29 - 0.83) / 0.56 = -2.
2. Less: 0.308, not 0.56, because each step adds more noise.
3. On 3 and -3. The printed mean |x| becomes 3.0.

Site mission: 1,994 of 4,000 with 60 steps and 1,957 with 10, about half both times. Noise lies evenly around zero, so each side gets half.

</details>
