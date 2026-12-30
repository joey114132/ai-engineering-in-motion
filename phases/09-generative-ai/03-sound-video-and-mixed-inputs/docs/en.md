# Sound, Video and Mixed Inputs

> See how sound, video and text all become rows of number pieces that one model can read.

**Type:** Build   **Prerequisites:** arrays, the idea of a token   **Time:** ~20 minutes

![Cover illustration for Sound, Video and Mixed Inputs](../assets/cover.jpg)

*AI-generated illustration (Z-Image Turbo)*

## In Plain Words

A model cannot hear or see. It reads rows of numbers. So every kind of input is first chopped into small pieces and lined up.

Sound becomes a picture of pitch over time, and a picture or a film becomes a grid of small tiles. Once everything is a row of pieces, one model can read words, pictures and sounds together.

## Key Terms

- **Spectrogram**: a picture of how strong each pitch is in each short slice of a sound.
- **Patch**: a small square tile cut from an image, flattened into one row of numbers.
- **Multimodal model**: one model that reads several kinds of input, such as text, sound and images, as one row of tokens.

## The Problem

A voice recording is thousands of numbers every second, and a film adds a whole picture every frame. How can a model that reads tokens take this in without drowning?

## The Concept

Cut each input into pieces, count the pieces, and watch the cost, because every piece looks at every other piece.

```text
1 second of sound: 8,000 numbers
window of 256, moved on by 128 each time
(8,000 - 256) / 128 = 60.5, so 60 moves
1 + 60 = 61 slices

image 64 by 64, patches 16 by 16
4 across x 4 down = 16 patches

video, 16 frames of that size
one patch per frame:     16 x 16 = 256 tokens
one patch per 2 frames:  8 x 16 = 128 tokens

attention pairs: tokens x tokens
256 x 256 = 65,536
128 x 128 = 16,384, a quarter

12 words and 2 images: 12 + 2 x 16 = 44
44 x 44 = 1,936 pairs
```

[![A spectrogram grows column by column as a window slides over a changing tone](../assets/clip.gif)](../assets/clip.mp4)

*The orange window slides over the wave (blue). Each slice adds one column below, and yellow marks the loudest pitch.*

![Text, sound and image pieces join into one sequence for one model](../assets/diagram-one-sequence.gif)

*Text (blue), sound (purple) and image (yellow) become one row of tokens (green) for one model (red).*

![Counting video tokens by sharing time](../assets/diagram-video-tokens.gif)

*One patch per frame: 256 tokens (red). A patch over two frames: 128 (green).*

![Spectrogram of a tone that changes pitch, and relative video cost](../assets/fig-spectrogram-and-tokens.gif)

*Left: yellow shows the pitch jump. Right: sharing time halves tokens (blue) and quarters attention pairs (orange).*

<details><summary>The math (optional)</summary>

Slices are `1 + floor((samples - window) / hop)`, where the hop is how far the window moves.

Each slice splits into pitch bins that are 8,000 / 256 = 31.25 Hz apart. A 440 Hz tone therefore peaks in bin 14, at 14 x 31.25 = 437.5 Hz, the nearest bin.

</details>

## Build It

`patchify` cuts an image into tiles and `spectrogram` slides a window over a wave.

```python
# a 4 by 4 image of 0 to 15, p = 2
# -> 0 1 4 5 | 2 3 6 7 | 8 9 12 13 | 10 11 14 15
def patchify(img, p):
    h, w, c = img.shape
    return img.reshape(h // p, p, w // p, p, c).transpose(0, 2, 1, 3, 4).reshape(-1, p * p * c)

# 1 second, 8,000 numbers -> 61 slices, 129 pitches each
def spectrogram(wave):
    window = np.hanning(WIN)          # fades both ends of a slice to 0
    n = 1 + (len(wave) - WIN) // HOP  # 61
    return np.array([np.abs(np.fft.rfft(window * wave[i * HOP:i * HOP + WIN])) for i in range(n)])
```

`unpatchify` puts the tiles back, so nothing is lost.

```bash
cd ai-engineering-in-motion
python3 -m pytest phases/09-generative-ai/03-sound-video-and-mixed-inputs -q
python3 phases/09-generative-ai/03-sound-video-and-mixed-inputs/code/main.py
```

## Use It

Real tools do the same cutting, with feature extractors for audio and processors for images. Compare their output shapes with `spectrogram` and `patchify`.

[![A toy robot taps a colorful xylophone with two mallets](../assets/h3-clip.gif)](../assets/h3-clip.mp4)

*Generated with MiniMax H3 from one picture and one text prompt, sound included.*

Sources: [Vision Transformer](https://arxiv.org/abs/2010.11929),
[CLIP](https://arxiv.org/abs/2103.00020),
[Transformers feature extractors](https://huggingface.co/docs/transformers/main_classes/feature_extractor),
[MiniMax H3](https://huggingface.co/Comfy-Org/MiniMax-H3).

## Ship It

`outputs/skill-token-budget-for-media.md` estimates how many tokens a clip, image or recording costs.

## Exercises

1. In `code/main.py`, change `WIN, HOP = 256, 128` to `WIN, HOP = 256, 64`. How many slices fill one second?
2. Which patch size cuts a 64 by 64 image into 64 tokens?
3. Add a third image to the 12 words. How many tokens and attention pairs is that?

<details><summary>Answers</summary>

1. 122. (8,000 - 256) / 64 = 121, and 121 + 1 = 122. A smaller hop makes more slices.
2. 8 by 8, since 8 across x 8 down = 64.
3. 12 + 3 x 16 = 60 tokens and 60 x 60 = 3,600 pairs. One more image nearly doubles the 1,936 pairs.

Site mission: 64 tokens, since 16 / 4 = 4 groups of 16 patches. That is 64 x 64 = 4,096 pairs, a quarter of 16,384.

</details>
