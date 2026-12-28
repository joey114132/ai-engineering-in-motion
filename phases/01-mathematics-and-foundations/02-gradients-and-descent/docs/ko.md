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
- **Learning rate**: 학습률입니다. 걸음을 구할 때 기울기에 곱하는 수이며 흔히 lr로 씁니다.
- **Gradient descent**: 경사 하강법입니다. 손실이 더 줄지 않을 때까지 기울기를 재고 그 반대로 걷는 일을 되풀이합니다.
- **Curvature**: 곡률입니다. 손실이 얼마나 급하게 휘는지입니다. 많이 휠수록 안전한 학습률은 작아집니다.

## 문제

모델에는 수천 개의 설정이 있고 손실의 전체 모양은 아무도 볼 수 없습니다. 지금 서 있는 곳의 손실과 기울기만 알 수 있습니다. 그것만으로 바닥에 닿을 수 있을까요?

## 개념

학습률에 따라 모델이 잘 배우거나, 너무 느리게 배우거나, 손실이 끝없이 커집니다.

[![같은 골짜기를 세 가지 걸음 폭으로 내려가는 세 경로](../assets/clip.gif)](../assets/clip.mp4)

*회색은 기어가고 초록은 바닥인 별에 도착하고 주황은 걸음마다 더 멀리 튀어 나갑니다.*

![기울기를 재고 걷는 되풀이 흐름](../assets/diagram-descent-loop.gif)

*기울기를 재고(Measure the slope, 파랑) 그 반대로 걷고(Step against it, 보라) 되풀이합니다(repeat, 초록). 지금 서 있는 곳의 기울기만 있으면 됩니다.*

(-2, 1.5)에서 바닥 (1, -0.5) 쪽으로 한 걸음만 직접 계산해 봅시다.

```text
기울기 = 곡률 x (지금 자리 - 바닥)
x: 2 x (-2 - 1)    = -6
y: 8 x (1.5 + 0.5) = 16

학습률 0.1로 한 걸음
x: -2 - 0.1 x (-6) = -1.4
y: 1.5 - 0.1 x 16  = -0.1

손실: 25 -> 6.4
```

이 골짜기는 y 방향이 가장 급하게 휘고 그 곡률은 8입니다. 한 걸음 걸을 때마다 바닥까지 남은 y 거리에 늘 같은 수가 곱해집니다.

```text
lr 0.1: 1 - 0.1 x 8 = 0.2
  2 -> 0.4 -> 0.08    도착

lr 0.3: 1 - 0.3 x 8 = -1.4
  2 -> -2.8 -> 3.92   점점 멀어짐
```

음수가 되었다는 것은 바닥을 지나 반대편으로 넘어갔다는 뜻입니다. 곱하는 수가 -1과 1 사이일 때만 거리가 줄어듭니다. 그래서 lr은 2를 가장 큰 곡률로 나눈 값인 2 / 8 = 0.25보다 작아야 합니다.

![한 골짜기를 세 가지 걸음 폭으로 내려가는 결과](../assets/diagram-step-sizes.gif)

*lr 0.01(노랑)이면 226걸음(226 steps to arrive), 0.1(초록)이면 21걸음이 걸리고 0.3(빨강)이면 끝내 도착하지 못합니다(never arrives).*

![학습률 네 가지의 걸음별 손실](../assets/fig-loss-by-rate.gif)

*세로축은 손실(loss), 가로축은 걸음(step)입니다. lr 0.25 아래에서는 손실이 줄고 그 위(주황)에서는 끝없이 커집니다. 눈금선이 한 칸 내려갈 때마다 손실은 1,000분의 1입니다.*

<details><summary>The math (optional)</summary>

손실은 `f(x, y) = (x - 1)² + 4(y + 0.5)²`이고 기울기는 `(2(x - 1), 8(y + 0.5))`입니다.

모든 곡률 c에 대해 `|1 - lr * c| < 1`이어야 거리가 줄어듭니다. 이 식을 풀면 `lr < 2 / c`이고 가장 큰 c가 한계를 정합니다.

</details>

## 만들기

```python
CURVE = [2.0, 8.0]  # how sharply the loss bends along x and y

def grad(p):  # the slope at spot p: [-2, 1.5] -> [-6, 16]
    return [CURVE[0] * (p[0] - 1), CURVE[1] * (p[1] + 0.5)]

def step(p, g, lr):  # [-2, 1.5], [-6, 16], 0.1 -> [-1.4, -0.1]
    return [c - lr * gc for c, gc in zip(p, g)]

def lr_limit():  # 2 / 8 -> 0.25
    return 2 / max(CURVE)
```

`descend`는 `step`을 되풀이합니다. `num_grad`는 공식 없이 기울기를 구합니다. 숫자를 조금 올린 값과 조금 내린 값을 비교합니다.

```text
x를 제곱한 값의 기울기, x = 3에서
(3.01 x 3.01 - 2.99 x 2.99) / 0.02 = 6
```

```bash
cd ai-engineering-roadmap-guide
python3 -m pytest phases/01-mathematics-and-foundations/02-gradients-and-descent -q
python3 phases/01-mathematics-and-foundations/02-gradients-and-descent/code/main.py
```

## 실제 도구로 보기

라이브러리는 기울기를 대신 구해 주고(automatic differentiation) SGD나 Adam 같은 걸음 규칙인 optimizer를 제공합니다.

Sources: [Dive into Deep Learning, calculus](https://d2l.ai/chapter_preliminaries/calculus.html),
[Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980).

## 결과물

`outputs/skill-learning-rate-check.md`는 학습 실행에서 학습률이 너무 작거나 너무 큰지 확인합니다.

## 연습 문제

1. 학습률 0.1로 (-1.4, -0.1)에서 두 번째 걸음을 손으로 계산해 보세요.
2. 이번에는 (3, 3)에서 출발합니다. `code/main.py` 맨 끝에 `print([f(p) < 0.001 for p in descend([3.0, 3.0], 0.1, 30)].index(True))`를 더하고 실행하세요. 손실이 처음으로 0.001보다 작아지는 것은 몇 번째 걸음인가요?
3. 같은 곳에 `print(num_grad(lambda p: abs(p[0]), [0.0]))`도 더해 보세요. 0이 출력됩니다. 이 0은 왜 진짜 기울기가 아닐까요?

<details><summary>정답</summary>

1. 기울기는 2 x (-2.4) = -4.8과 8 x 0.4 = 3.2이므로 (-0.92, -0.42)에 도착합니다.
2. 출발점을 0번째로 세면 19번째 걸음입니다.
3. 0의 왼쪽 기울기는 -1이고 오른쪽 기울기는 +1입니다. 그래서 0에는 하나로 정해지는 기울기가 없습니다.

사이트 미션: 상한은 0.1이고 0.01만 통합니다. 0.1이면 곱하는 수가 1 - 0.1 x 20 = -1이라서 y가 두 자리 사이를 끝없이 오갑니다.

</details>
