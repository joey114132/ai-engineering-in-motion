# 소리와 영상과 섞인 입력 (Sound, Video and Mixed Inputs)

> 소리와 영상과 글이 모두 모델 하나가 읽을 수 있는 숫자 조각의 줄이 되는 모습을 봅니다.

**유형:** 만들기   **선수 지식:** 배열, token이라는 개념   **시간:** 약 20분

![소리와 영상과 섞인 입력 (Sound, Video and Mixed Inputs) 표지 그림](../assets/cover.jpg)

*AI로 만든 그림 (Z-Image Turbo)*

## 쉽게 말하면

모델은 듣지도 보지도 못해요. 숫자의 줄을 읽을 뿐이에요. 그래서 어떤 입력이든 먼저 작은 조각으로 잘라 한 줄로 세워요.

소리는 시간에 따른 음높이 그림이 되고 사진이나 영화는 작은 타일의 격자가 돼요. 모든 것이 조각의 줄이 되면 모델 하나가 글과 그림과 소리를 함께 읽을 수 있어요.

## 핵심 용어

- **Spectrogram**: 소리를 짧게 자른 조각마다 음높이별 세기가 얼마인지 보여 주는 그림입니다.
- **Patch**: 이미지에서 잘라 낸 작은 네모 타일을 숫자 한 줄로 펼친 것입니다.
- **Multimodal model**: 글과 소리와 이미지처럼 여러 종류의 입력을 token 한 줄로 읽는 모델 하나입니다.

## 문제

목소리 녹음은 1초에 숫자가 수천 개이고 영화는 프레임마다 그림 한 장이 더해집니다. token을 읽는 모델이 이렇게 많은 숫자를 어떻게 감당할 수 있을까요?

## 개념

입력을 조각으로 자르고 조각 수를 세고 비용을 지켜봅니다. 조각 하나하나가 나머지 조각을 모두 보기 때문입니다.

```text
소리 1초: 숫자 8,000개
256개짜리 창을 128개씩 옮김
(8,000 - 256) / 128 = 60.5이므로 60번 옮김
1 + 60 = 61조각

64 x 64 이미지, 16 x 16 patch
가로 4 x 세로 4 = patch 16개

같은 크기 프레임 16장짜리 영상
프레임마다 patch:       16 x 16 = token 256개
2장에 걸친 patch:       8 x 16 = token 128개

attention 쌍: token 수 x token 수
256 x 256 = 65,536
128 x 128 = 16,384, 4분의 1

낱말 12개와 이미지 2장: 12 + 2 x 16 = 44
44 x 44 = 1,936쌍
```

[![음이 바뀌는 소리 위로 창이 미끄러지며 스펙트로그램이 한 열씩 자라는 영상](../assets/clip.gif)](../assets/clip.mp4)

*주황색 창이 파형(파란색) 위를 미끄러집니다. 조각마다 아래에 열이 하나씩 더해지고 노란색이 가장 센 음높이(loudest pitch)입니다.*

![글과 소리와 이미지 조각이 한 줄이 되어 모델 하나로 들어가는 그림](../assets/diagram-one-sequence.gif)

*글(Text, 파란색), 소리(Sound, 보라색), 이미지(Image, 노란색)가 token 한 줄(초록색)이 되어 모델 하나(빨간색)로 들어갑니다.*

![시간을 나눠 쓰는 영상 token 세기](../assets/diagram-video-tokens.gif)

*프레임마다 patch를 쓰면 token이 256개(빨간색)이고 두 장에 걸치게 하면 128개(초록색)입니다.*

![음높이가 바뀌는 소리의 스펙트로그램과 영상 비용 비교](../assets/fig-spectrogram-and-tokens.gif)

*왼쪽의 노란색은 음높이가 뛰는 모습입니다. 오른쪽에서 patch 하나가 두 장에 걸치면 token(파란색)은 절반, attention 쌍(attention pairs, 주황색)은 4분의 1이 됩니다.*

<details><summary>The math (optional)</summary>

조각 수는 `1 + floor((표본 수 - window) / hop)`입니다. hop은 창을 옮기는 거리입니다.

조각마다 음높이가 8,000 / 256 = 31.25 Hz 간격의 칸(bin)으로 나뉩니다. 그래서 440 Hz 소리는 가장 가까운 bin 14, 곧 14 x 31.25 = 437.5 Hz에서 가장 셉니다.

</details>

## 만들기

`patchify`는 이미지를 타일로 자르고 `spectrogram`은 파형 위로 창을 미끄러뜨립니다.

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

`unpatchify`가 타일을 다시 붙이므로 잃는 것은 없습니다.

```bash
cd ai-engineering-in-motion
python3 -m pytest phases/09-generative-ai/03-sound-video-and-mixed-inputs -q
python3 phases/09-generative-ai/03-sound-video-and-mixed-inputs/code/main.py
```

## 실제 도구로 보기

실제 도구도 같은 조각내기를 합니다. 소리에는 feature extractor를 이미지에는 processor를 씁니다. 출력 모양을 `spectrogram`과 `patchify`와 비교해 보세요.

[![장난감 로봇이 채 두 개로 알록달록한 실로폰을 친다](../assets/h3-clip.gif)](../assets/h3-clip.mp4)

*Generated with MiniMax H3. 그림 한 장과 글 한 줄로 소리까지 만든 클립입니다.*

Sources: [Vision Transformer](https://arxiv.org/abs/2010.11929),
[CLIP](https://arxiv.org/abs/2103.00020),
[Transformers feature extractors](https://huggingface.co/docs/transformers/main_classes/feature_extractor),
[MiniMax H3](https://huggingface.co/Comfy-Org/MiniMax-H3).

## 결과물

`outputs/skill-token-budget-for-media.md`는 영상 클립이나 이미지나 녹음이 token을 몇 개 쓰는지 어림해 줍니다.

## 연습 문제

1. `code/main.py`에서 `WIN, HOP = 256, 128`을 `WIN, HOP = 256, 64`로 바꾸세요. 1초는 몇 조각이 됩니까?
2. 64 x 64 이미지가 token 64개가 되려면 patch 크기는 얼마여야 합니까?
3. 낱말 12개에 이미지를 세 장 붙이세요. token과 attention 쌍은 각각 몇 개입니까?

<details><summary>정답</summary>

1. 122조각입니다. (8,000 - 256) / 64 = 121이고 121 + 1 = 122입니다. 옮기는 거리가 짧으면 조각이 늘어납니다.
2. 8 x 8입니다. 가로 8 x 세로 8 = 64입니다.
3. 12 + 3 x 16 = 60 token이고 60 x 60 = 3,600쌍입니다. 이미지 한 장이 늘면 1,936쌍이 거의 두 배가 됩니다.

사이트 미션: 16 / 4 = 4묶음에 patch가 16개씩이라 token 64개입니다. 64 x 64 = 4,096쌍으로 16,384쌍의 4분의 1입니다.

</details>
