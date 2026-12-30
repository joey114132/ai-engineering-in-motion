# 미세 조정하고 줄이기 (Fine-Tune and Shrink)

> 큰 모델의 아주 작은 일부만 훈련해 새 것을 가르치고, 반올림으로 크기를 줄입니다.

**유형:** 만들기   **선수 지식:** 행렬, gradient descent   **시간:** 약 15분

![미세 조정하고 줄이기 (Fine-Tune and Shrink) 표지 그림](../assets/cover.jpg)

*AI로 만든 그림 (Z-Image Turbo)*

## 쉽게 말하면

얼려 둔 모델은 인쇄된 포스터와 같아요. LoRA는 포스터는 그대로 두고 그 위에 얇은 덧판을 훈련해요. 덧판은 작은 종이 두 장을 곱해서 만들고 바뀌는 내용을 전부 담아요.

quantization은 모든 가중치를 거친 눈금에 맞춰 반올림해서 모델이 더 적은 메모리에 들어가게 해요. 눈금 간격은 가장 큰 가중치로 정해지므로 이상치 하나가 있으면 작은 가중치도 모두 더 거칠게 반올림돼요.

## 핵심 용어

- **Open weights**: 훈련된 숫자를 내려받아 직접 돌릴 수 있는 모델입니다. 어떻게 쓸 수 있는지는 license가 정합니다.
- **Fine-tuning**: 미리 훈련된 모델을 내 예시로 더 훈련해서 스타일이나 작업을 배우게 하는 일입니다.
- **LoRA**: 모델을 얼려 두고 작은 행렬 두 개를 훈련해서 그 곱을 큰 행렬에 더하는 fine-tuning입니다.
- **Quantization**: 가중치마다 더 적은 비트로 저장하는 일입니다. 메모리는 아끼지만 반올림 오차가 생깁니다.

## 문제

수십억 개의 숫자를 가진 모델은 내 노트북의 메모리에 들어가지 않고 전부 훈련하는 것도 비용이 너무 큽니다. 아주 작은 일부만 훈련하고 결과를 망가뜨리지 않으면서 더 적은 메모리에 저장하려면 어떻게 해야 할까요?

## 개념

두 방법 모두 구조에 기댑니다. 쓸모 있는 변화는 rank가 작고 대부분의 가중치는 작습니다.

```text
4096 x 4096 층 하나에 rank 8 LoRA
모든 가중치:   4096 x 4096 = 16,777,216
A와 B만:       2 x 4096 x 8 = 65,536
전체의 0.39퍼센트

0.3, -0.5, 0.9를 3비트로 반올림
3비트면 0 양쪽으로 눈금이 3개씩
간격 = 가장 큰 값 / 3 = 0.9 / 3 = 0.3
0.3 -> 0.3    -0.5 -> -0.6    0.9 -> 0.9

가장 큰 가중치를 9.0으로 바꾸면
간격 = 9.0 / 3 = 3
0.3 -> 0      -0.5 -> 0       9.0 -> 9.0
이상치 하나가 작은 가중치를 지워 버림

메모리: 70억 x 4비트 / 8 = 3.5GB
```

[![가중치를 점점 적은 비트로 반올림하며 계단이 거칠어지는 영상](../assets/clip.gif)](../assets/clip.mp4)

*회색 점은 원래 가중치(original weights)이고 파란 선은 반올림한 값(after rounding)입니다. 8비트에서 2비트로 갈수록 계단이 거칠어집니다.*

![LoRA가 얼린 층 옆에 작은 훈련 경로를 더하는 모습](../assets/diagram-lora.gif)

*얼린 층(Frozen W, 회색)과 훈련하는 작은 경로(보라색)가 같은 입력을 받고 결과를 더합니다(초록색).*

![이상치 하나가 텐서 전체의 거친 간격을 정하는 모습](../assets/diagram-outlier.gif)

*8비트에서 가중치 전체에 간격 하나를 쓰면 평균 오차가 0.061(빨간색)입니다. 블록마다 간격을 쓰면 0.0085(초록색)입니다.*

![rank별 LoRA 손실과 비트별 반올림 오차](../assets/fig-rank-and-outlier.gif)

*왼쪽에서 rank 1(주황색)은 멈추고 rank 2(파란색)는 계속 내려갑니다. 오른쪽에서 전체에 간격 하나(one step, 주황색)는 블록마다 간격을 쓸 때(파란색)보다 오차가 큽니다.*

<details><summary>The math (optional)</summary>

LoRA는 `W`를 `W + B A`로 바꿉니다. `A`는 r 곱하기 d이고 `B`는 d 곱하기 r입니다. `d²` 대신 `2dr`개의 숫자만 훈련합니다. `B`는 0에서 시작하므로 훈련은 얼린 모델에서 출발합니다.

`b`비트에서는 0 양쪽으로 `2^(b-1) - 1`개의 눈금이 있습니다. 8비트면 127개이므로 30짜리 이상치가 있으면 간격이 30 / 127 = 0.236입니다. 블록으로 나누면 블록 하나만 이 간격을 씁니다.

</details>

## 만들기

`lora_fit`은 `A`와 `B`만 훈련하고 `quantize`는 블록마다 자기 눈금에 맞춰 반올림합니다.

```python
# W0 frozen, W1 wanted, both 8 by 8
# lora_fit(W0, W1, 2) -> loss falls from 1.737 to 0.00005
def lora_fit(W0, W1, r, steps=400, lr=0.05, seed=0):
    rng = np.random.default_rng(seed)
    d = W0.shape[0]
    A, B = rng.normal(0, 0.1, (r, d)), np.zeros((d, r))  # B is 0: start from W0
    X = rng.normal(size=(d, 64))       # 64 random inputs
    losses = []
    for _ in range(steps):
        E = (W0 + B @ A) @ X - W1 @ X  # how far off the outputs are
        losses.append(float((E**2).mean()))
        G = 2 * E @ X.T / E.size
        A, B = A - lr * B.T @ G, B - lr * G @ A.T  # W0 never changes
    return A, B, losses

# quantize([0.3, -0.5, 0.9], 3) -> 0.3, -0.6, 0.9
def quantize(w, bits, block=None):
    w = np.asarray(w, float)
    levels, size = 2 ** (bits - 1) - 1, block or w.size  # 3 bits: 3 levels
    out = np.empty_like(w)
    for i in range(0, w.size, size):
        chunk = w[i:i + size]
        step = np.abs(chunk).max() / levels or 1.0       # 0.9 / 3 = 0.3
        out[i:i + size] = np.round(chunk / step) * step
    return out
```

rank 1은 rank 2 변화를 맞히지 못해서 손실이 더 내려가지 않습니다.

```bash
cd ai-engineering-in-motion
python3 -m pytest phases/08-large-language-models/03-fine-tune-and-shrink -q
python3 phases/08-large-language-models/03-fine-tune-and-shrink/code/main.py
```

## 실제 도구로 보기

PEFT는 실제 모델에 LoRA를 훈련하고 Transformers는 quantization된 가중치를 불러옵니다. open model을 돌리기 전에 model card에서 license와 크기부터 읽으세요.

Sources: [LoRA paper](https://arxiv.org/abs/2106.09685), [PEFT docs](https://huggingface.co/docs/peft/index),
[Transformers quantization](https://huggingface.co/docs/transformers/main/en/quantization/overview),
[LLM.int8()](https://arxiv.org/abs/2208.07339).

## 결과물

`outputs/skill-lora-and-quantization-check.md`는 LoRA 훈련을 계획하고 quantization에 이상치가 있는지 확인해 줍니다.

## 연습 문제

1. 512 x 512 층에서 rank 4 LoRA는 숫자 몇 개를 훈련합니까? 전체의 얼마입니까?
2. 가중치 130억 개는 8비트와 4비트에서 메모리를 각각 얼마나 차지합니까?
3. 이 레슨의 변화는 rank 2입니다. 변화가 rank 3이라면 어느 LoRA rank가 맞힐 수 있고 rank 2는 어떻게 됩니까?

<details><summary>정답</summary>

1. 262,144개 중 2 x 512 x 4 = 4,096개입니다. 64분의 1로 약 1.6퍼센트입니다.
2. 8비트는 가중치마다 1바이트라 13GB이고 4비트는 6.5GB입니다.
3. rank 3입니다. rank 2는 그 변화를 표현할 수 없어서 지금의 rank 1처럼 0에 닿지 못하고 멈춥니다.

사이트 미션: 8비트에서 간격 하나를 쓸 때 오차가 0.061에서 0.0078로 내려갑니다. 이제 가장 큰 가중치가 3.9쯤 되는 평범한 값이라 간격이 다시 작아집니다.

</details>
