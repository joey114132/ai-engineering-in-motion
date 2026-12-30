# 다음 낱말 뽑기 (Sampling the Next Word)

> 다음 낱말의 확률을 글로 바꾸는 법과 탐욕이 반복하는 이유, 필터가 샘플링을 지켜 주는 방법을 봅니다.

**유형:** 만들기   **선수 지식:** 확률, softmax   **시간:** 약 15분

![다음 낱말 뽑기 (Sampling the Next Word) 표지 그림](../assets/cover.jpg)

*AI로 만든 그림 (Z-Image Turbo)*

## 쉽게 말하면

모델은 다음에 올 낱말마다 확률을 주고 어떻게 하나를 고를지는 우리가 정해요. 언제나 확률이 가장 높은 낱말만 고르는 건 매일 좋아하는 음식만 시키는 것과 같아요. 놀랄 일이 없고 곧 같은 말을 되풀이해요.

우연에 맡기면 변화가 생기지만 드문 낱말이 가끔 뽑혀요. 그래서 먼저 가능성이 낮은 낱말을 메뉴에서 지워요. top-k는 정해진 개수만 남기고 top-p는 확률의 대부분을 덮을 만큼만 남겨요.

## 핵심 용어

- **Greedy decoding**: 다음 token 중 가장 그럴듯한 하나를 언제나 고르는 방법입니다. 빠르지만 되풀이하기 쉽습니다.
- **Temperature**: 높이면 확률이 평평해지고 낮추면 뾰족해지는 조절 다이얼입니다.
- **Top-k**: 가장 그럴듯한 token k개만 남기고 그 안에서 뽑습니다.
- **Top-p**: 가장 그럴듯한 token부터 차례로 담다가 확률의 합이 p에 닿으면 멈추고 담은 것 안에서 뽑습니다.

## 문제

탐욕 모델은 "the" 다음에 "the cat the cat the cat"을 내놓습니다. 일반 샘플링은 반복을 피하지만 가끔 말이 안 되는 낱말을 고릅니다. 엉뚱한 낱말 없이 변화를 지키려면 어떻게 해야 할까요?

## 개념

디코딩은 확률과 뽑기 사이의 필터이고 어디서 자르느냐가 반복과 엉뚱함을 가릅니다.

```text
"The weather today is" 다음 낱말
          확률     누적합
sunny     0.405    0.405
cloudy    0.246    0.651
rainy     0.149    0.800
warm      0.090    0.890
cold      0.067    0.957
windy, purple, banana: 나머지

top-p 0.9
4개는 0.890이라 모자람
5개면 0.957이므로 5개를 남김
합이 다시 1이 되게 0.957로 나눔
sunny: 0.405 / 0.957 = 0.42

top-k 3: 언제나 3개를 남김
```

[![p가 커질수록 확률 막대가 꼬리부터 회색으로 바뀌는 영상](../assets/clip.gif)](../assets/clip.mp4)

*파란 막대는 남은 낱말이고 회색 막대는 잘린 낱말입니다. 주황색 실선은 누적합이고 점선은 p입니다.*

![점수, temperature, softmax, 자르기, 뽑기](../assets/diagram-pipeline.gif)

*샘플링은 꼬리를 자른(Cut the tail, 노란색) 다음 뽑습니다(Draw, 초록색). 탐욕은 뽑기를 건너뜁니다.*

![탐욕은 한 쌍을 되풀이하고 샘플링은 변화가 있다](../assets/diagram-greedy-vs-sampling.gif)

*같은 확률에서 탐욕(Greedy, 빨간색)은 낱말 쌍의 93%를 되풀이하고 top-p(초록색)는 47%를 되풀이합니다.*

![top-p가 남기는 낱말 수와 방법별 반복 비율](../assets/fig-cutoff-and-repeats.gif)

*왼쪽에서 확신하는 모델(sharp, 주황색)은 확신이 없는 모델(flat, 파란색)보다 적게 남깁니다. 오른쪽에서 탐욕(주황색)이 가장 많이 되풀이합니다. top-p 막대는 20번 실행한 평균이라 위 그림의 47%(한 번 실행)와 다릅니다.*

<details><summary>The math (optional)</summary>

낱말마다 점수 `z`가 있고 softmax가 점수를 확률로 바꿉니다. `p_i = exp(z_i / T) / sum_j exp(z_j / T)`입니다. sunny는 3.0점이고 cloudy는 2.5점이므로 `T = 1`에서 sunny가 `exp(0.5)` = 1.65배 더 그럴듯합니다. 0.405 / 0.246과 같은 값입니다.

</details>

## 만들기

`top_p`는 가장 그럴듯한 낱말부터 내려가며 누적합이 `q`에 닿을 때까지 남기고 살아남은 것을 다시 정규화합니다.

```python
# top_p([0.6, 0.3, 0.1], 0.8) -> 0.667, 0.333, 0
def top_p(p, q):
    keep, total = set(), 0.0
    for i in sorted(range(len(p)), key=lambda i: -p[i]):
        keep.add(i)
        total += p[i]   # 0.6, then 0.9
        if total >= q:  # 0.9 reaches 0.8, so stop
            break
    return renorm([x if i in keep else 0.0 for i, x in enumerate(p)])
```

`generate`는 temperature와 필터를 적용한 다음 가장 높은 낱말을 고르거나 무작위로 뽑습니다.

```bash
cd ai-engineering-in-motion
python3 -m pytest phases/09-generative-ai/01-sampling-the-next-word -q
python3 phases/09-generative-ai/01-sampling-the-next-word/code/main.py
```

## 실제 도구로 보기

Transformers의 `generate`는 같은 다이얼을 `do_sample`, `temperature`, `top_k`, `top_p`로 제공합니다. 거기에 내 값을 넣어 보고 레슨과 비교하세요.

Sources: [text generation strategies](https://huggingface.co/docs/transformers/generation_strategies),
[Neural Text Degeneration](https://arxiv.org/abs/1904.09751).

## 결과물

`outputs/skill-sampling-settings.md`는 작업에 맞는 디코딩 설정을 고르고 그 득실을 설명해 줍니다.

## 연습 문제

1. 낱말 네 개의 확률이 0.5, 0.3, 0.15, 0.05입니다. top-p는 0.7에서 몇 개, 0.9에서 몇 개를 남깁니까?
2. "the" 다음은 cat 0.45, dog 0.35, sun 0.20입니다. top-k 2를 적용한 다음 top-p 0.5를 적용하세요. 무엇이 남습니까?
3. `code/main.py`에서 `LOGITS = [3.0,`을 `LOGITS = [5.0,`으로 바꾸세요. 이제 top-p 0.9는 몇 개를 남깁니까?

<details><summary>정답</summary>

1. 0.7에서는 0.5 + 0.3 = 0.8이므로 두 개입니다. 0.9에서는 0.8 + 0.15 = 0.95이므로 세 개입니다.
2. top-k를 거치면 cat 0.45 / 0.8 = 0.56과 dog 0.44가 남습니다. cat 하나로 0.5를 넘으므로 cat만 남습니다. 남은 낱말이 하나면 우연이 없으므로 탐욕과 같습니다.
3. 두 개입니다. sunny가 0.834, cloudy가 0.068이라 합이 0.902입니다. 모델이 확신하면 목록이 짧아집니다.

사이트 미션: 0.85에서는 세 개가 0.800에 그치므로 4개가 남습니다. 0.6에서는 0.405 + 0.246 = 0.651이므로 2개가 남습니다.

</details>
