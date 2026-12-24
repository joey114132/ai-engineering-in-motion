# 기울기와 경사 하강법 (Gradients and Descent)

> 모델이 기울기를 느끼며 아래로 내려가 가장 좋은 설정을 찾는 방법을 배웁니다.

**유형:** 만들기   **선수 지식:** 고등학교 수준 대수, 벡터와 행렬, Python 기초   **시간:** 약 15분

![기울기와 경사 하강법 (Gradients and Descent) 표지 그림](../assets/cover.jpg)

*AI로 만든 그림 (Z-Image Turbo)*

## 쉽게 말하면

경사 하강법(gradient descent)은 아래쪽으로 한 걸음씩 되풀이해서 내려가 손실(loss)의 가장 낮은 곳을 찾는 방법이에요. 안개 낀 언덕에서는 발밑이 어느 쪽으로 기울었는지만 느낄 수 있고 더 가파른 곳에서는 걸음을 더 크게 내디뎌요.

걸음 폭이 너무 크면 골짜기 바닥을 넘어서 반대쪽 비탈의 더 높은 곳에 내려앉아요. 그 비탈은 더 가팔라서 다음 걸음은 더 커지고 더 높은 곳에 닿아요.

## 핵심 용어

- **Loss**: 손실입니다. 모델이 얼마나 틀렸는지를 나타내는 숫자 하나입니다. 학습은 이 값을 작게 만들려고 합니다.
- **Gradient**: 기울기입니다. 설정마다 손실이 얼마나 기울어 있는지입니다. 위쪽을 가리키므로 반대로 걸어야 합니다.
- **Learning rate**: 학습률입니다. 기울기 한 단위당 얼마나 걸을지이며 흔히 lr로 씁니다.
- **Gradient descent**: 경사 하강법입니다. 손실이 더 줄지 않을 때까지 기울기를 재고 그 반대로 걷는 일을 되풀이합니다.
- **Curvature**: 곡률입니다. 손실이 얼마나 급하게 휘는지입니다. 가장 큰 곡률이 안전한 학습률의 상한을 정합니다.

## 문제

모델에는 수천 개의 설정이 있고 손실의 전체 모양은 아무도 볼 수 없습니다. 지금 서 있는 곳의 손실과 기울기만 알 수 있습니다. 그것만으로 바닥에 닿을 수 있을까요?

## 개념

학습은 손실이 줄어드는 쪽으로 내려가는 일입니다. 그래서 학습률에 따라 모델이 잘 배우거나, 너무 느리게 배우거나, 손실이 끝없이 커집니다.

[![같은 골짜기를 세 가지 걸음 폭으로 내려가는 세 경로](../assets/clip.gif)](../assets/clip.mp4)

*회색은 기어가고 초록은 도착하고 주황은 걸음마다 더 멀리 튀어 나갑니다.*

![기울기를 재고 걷는 되풀이 흐름](../assets/diagram-descent-loop.gif)

*이 되풀이에는 지금 서 있는 곳의 기울기만 있으면 됩니다.*

![한 골짜기를 세 가지 걸음 폭으로 내려가는 결과](../assets/diagram-step-sizes.gif)

*너무 작으면 226걸음, 0.1이면 21걸음이 걸리고 0.3이면 끝내 도착하지 못합니다.*

![학습률 네 가지의 걸음별 손실](../assets/fig-loss-by-rate.gif)

*lr 0.25 아래에서는 손실이 줄고 그 위에서는 끝없이 커집니다. 눈금선이 한 칸 내려갈 때마다 손실은 1,000분의 1입니다.*

<details><summary>The math (optional)</summary>

손실은 `f(x, y) = (x - 1)² + 4(y + 0.5)²`이고 바닥은 (1, -0.5)이며 (-2, 1.5)에서 시작하는 손실은 25입니다. 기울기는 `(2(x - 1), 8(y + 0.5))`이고 한 걸음은 `p - lr * 기울기`입니다.

한 걸음마다 바닥까지의 거리에 `1 - lr * c`가 곱해집니다. c는 곡률로 x 방향은 2이고 y 방향은 8입니다. `|1 - lr * c| < 1`일 때만 거리가 줄어서 `lr < 2 / 8 = 0.25`입니다. lr 0.1에서 곱해지는 값은 0.8과 0.2입니다. lr 0.3에서 y 방향 값은 -1.4라서 걸음마다 넘어가면서 커집니다.

</details>

## 만들기

```python
CURVE = [2.0, 8.0]  # how sharply the loss bends along x and y

def f(p):  # the loss, floor at (1, -0.5)
    return CURVE[0] / 2 * (p[0] - 1) ** 2 + CURVE[1] / 2 * (p[1] + 0.5) ** 2

# at (-2, 1.5) the loss is 25 and the slope is [2 * (-2 - 1), 8 * (1.5 + 0.5)] = [-6, 16]
# one step at lr 0.1: [-2 - 0.1 * -6, 1.5 - 0.1 * 16] = [-1.4, -0.1], loss 6.4
```

한 걸음마다 바닥까지의 y 방향 거리에 `1 - lr * 8`이 곱해집니다.

```python
1 - 0.1 * 8  #  0.2: a fifth is left
1 - 0.3 * 8  # -1.4: lands on the other side, farther away
```

이 값이 -1과 1 사이일 때만 거리가 줄어듭니다. 그래서 lr은 2를 가장 큰 곡률로 나눈 값인 2 / 8 = 0.25보다 작아야 합니다.

각 숫자를 조금 올리고 내려 비교해도 기울기를 구할 수 있습니다. 어떤 손실에도 통합니다.

```python
# x squared at 3: (3.01**2 - 2.99**2) / 0.02 = 6, the slope
def num_grad(fn, p, h=1e-5):
    out = []
    for i in range(len(p)):
        up, down = list(p), list(p)
        up[i] += h
        down[i] -= h
        out.append((fn(up) - fn(down)) / (2 * h))
    return out
```

`step`은 기울기 반대쪽으로 옮기고 `descend`는 그것을 되풀이합니다. `lr_limit()`은 `2 / max(CURVE)`를 돌려주며 지금은 0.25입니다.

```bash
cd ai-engineering-roadmap-guide
python3 -m pytest phases/01-mathematics-and-foundations/02-gradients-and-descent -q
python3 phases/01-mathematics-and-foundations/02-gradients-and-descent/code/main.py
```

## 실제 도구로 보기

라이브러리는 기울기를 대신 구해 주고(automatic differentiation) SGD나 Adam 같은 걸음 규칙인 optimizer를 제공합니다. `num_grad`를 손으로 구한 기울기인 `code/main.py`의 `grad`와 비교해 보세요.

Sources: [Dive into Deep Learning, calculus](https://d2l.ai/chapter_preliminaries/calculus.html),
[Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980).

## 결과물

`outputs/skill-learning-rate-check.md`는 학습 실행에서 학습률이 너무 작거나 너무 큰지 확인합니다.

## 연습 문제

1. `CURVE`를 `[2.0, 20.0]`으로 바꾸고 새 `lr_limit()`을 예측하세요.
2. `CURVE`를 `[2.0, 8.0]`로 되돌린 다음 `[3.0, 3.0]`에서 lr 0.1로 `descend`를 돌려 손실이 몇 번째 걸음에 처음 0.001보다 작아지는지 찾으세요.
3. `def g(p): return abs(p[0])`를 쓰고 `num_grad(g, [0.0])`을 돌려 거기에 진짜 기울기가 없는 이유를 설명하세요.
