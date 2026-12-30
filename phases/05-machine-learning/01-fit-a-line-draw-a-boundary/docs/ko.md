# 직선을 맞추고 경계를 긋기 (Fit a Line, Draw a Boundary)

> supervised learning 두 가지입니다. 직선으로 숫자를 예측하고 경계로 범주를 고릅니다.

**유형:** 만들기   **선수 지식:** 벡터와 행렬, 기울기와 경사 하강법   **시간:** 약 20분

![직선을 맞추고 경계를 긋기 (Fit a Line, Draw a Boundary) 표지 그림](../assets/cover.jpg)

*AI로 만든 그림 (Z-Image Turbo)*

## 쉽게 말하면

선생님이 지난 시험 점수와 공부한 시간을 나란히 보여 줘요. 규칙을 찾아내면 새 학생의 점수를 짐작할 수 있어요. 이것이 supervised learning이에요. 정답이 붙은 예시로 배워요.

답이 숫자면 점들 사이로 직선을 그어요. 답이 범주면 집단 사이에 경계를 그어요. 어느 쪽이든 먼저 추측하고 실수가 줄 때까지 조금씩 고쳐요.

## 핵심 용어

- **Regression**: 점수처럼 숫자를 예측합니다.
- **Classification**: 합격 여부처럼 범주를 예측합니다.
- **Gradient descent**: 오차가 줄어드는 쪽으로 규칙을 조금씩 계속 고칩니다.
- **Baseline**: 평균만 말하는 것처럼 진짜 모델이 이겨야 하는 단순한 추측입니다.
- **Recall**: 실제 class 1 행 중 모델이 찾아낸 비율입니다.

## 문제

공부 시간과 점수가 있는 학생 30명과 두 집단으로 나뉜 점 80개가 있습니다. 규칙 하나가 두 경우 모두 단순한 baseline을 이길 수 있을까요?

## 개념

두 모델 모두 입력의 가중합입니다. regression은 그 합을 답으로 읽습니다. classification은 합을 sigmoid에 넣어 확률로 바꾸고 threshold에서 자릅니다.

gradient descent 한 걸음을 손으로 해 봅니다.

```text
학생 둘: (x 0, y 1)과 (x 1, y 3)
규칙: 추측 = w x + b, w 0과 b 0에서 시작
learning rate(lr) 0.5

추측은 0과 0, 빗나간 값은 -1과 -3
오차: (1 + 9) / 2 = 5

w의 기울기: 2 x (-1 x 0 + -3 x 1) / 2 = -3
b의 기울기: 2 x (-1 + -3) / 2 = -4
w = 0 - 0.5 x -3 = 1.5
b = 0 - 0.5 x -4 = 2

추측은 2와 3.5, 빗나간 값은 1과 0.5
오차: (1 + 0.25) / 2 = 0.625
```

[![gradient descent가 돌면서 직선과 경계가 자리 잡는 영상](../assets/clip.gif)](../assets/clip.mp4)

*위쪽에서는 파란 직선의 오차(error)가 1.79에서 0.14로 줄어듭니다. 주황 점선은 항상 평균만 말합니다(always the mean). 아래쪽에서는 class 0(주황색)과 class 1(파란색) 사이의 검은 경계(boundary)가 정확도 0.96에 이르고 찍기(guessing)는 0.50에 머뭅니다.*

![regression은 숫자를 classification은 범주를 답한다](../assets/diagram-two-answers.gif)

*배운 규칙(Learned rule, 보라색) 하나가 숫자나 범주(초록색)로 답할 수 있습니다.*

![추측하고 재고 고치고 반복하는 순환](../assets/diagram-fit-by-steps.gif)

*한 번 돌 때마다 오차를 재고(노란색) 규칙을 고치고(보라색) baseline을 이기는지 확인합니다(빨간색).*

![맞춘 직선과 threshold의 효과](../assets/fig-line-and-threshold.gif)

*왼쪽에서 직선(파란색)의 오차는 평균만 말할 때(주황색)의 12분의 1입니다. 오른쪽에서 threshold를 낮추면 recall(파란색)은 오르지만 정확도(accuracy, 주황색)는 내려갈 수 있습니다.*

<details><summary>The math (optional)</summary>

직선은 y = wx + b입니다. 오차는 (wx + b - y)^2의 평균이고 한 걸음마다 w와 b를 그 오차의 기울기 반대쪽으로 옮깁니다.

분류기는 점수 z를 확률 p = 1 / (1 + e^-z)로 바꿉니다. 경계 위의 점은 z = 0이므로 p = 0.5입니다.

</details>

## 만들기

제곱 오차에 gradient descent를 쓰고 정확한 해로 확인합니다.

```python
# x = [0, 1], y = [1, 3], w = b = 0, lr = 0.5
r = w * x + b - y  # misses: [-1, -3]
w, b = w - lr * 2 * np.mean(r * x), b - lr * 2 * np.mean(r)  # 1.5, 2.0
```

logistic 버전은 같은 반복에 sigmoid를 넣습니다.

```python
# X: 80 rows of 2 numbers, y: 0 or 1 for each row
p = sigmoid(X @ w + b)  # 80 probabilities, all 0.5 while w and b are 0
w, b = w - lr * X.T @ (p - y) / len(y), b - lr * np.mean(p - y)
```

```bash
cd ai-engineering-in-motion
python3 -m pytest phases/05-machine-learning/01-fit-a-line-draw-a-boundary -q
python3 phases/05-machine-learning/01-fit-a-line-draw-a-boundary/code/main.py
```

## 실제 도구로 보기

실무에서는 scikit-learn의 `LinearRegression().fit(X, y)`나 `LogisticRegression().fit(X, y)`를 부릅니다. 그 계수를 `fit_line_exact()`와 비교해 보세요.

Sources: [scikit-learn linear models](https://scikit-learn.org/stable/modules/linear_model.html).

## 결과물

`outputs/skill-baseline-first.md`는 모델이 단순한 baseline을 이긴다는 것을 먼저 증명하게 합니다.

## 연습 문제

1. 손으로 한 걸음을 learning rate 5로 다시 해 보세요. 새 오차는 얼마입니까?
2. `code/main.py`의 마지막 줄에서 `(0.7, 0.5, 0.3)`을 `(0.3, 0.2, 0.1)`로 바꾸세요. 이 threshold 세 개 가운데 recall이 1.0인 가장 높은 값은 무엇입니까?
3. 20행 가운데 class 1이 8행이고 class 0이 12행입니다. 모델이 8행 중 6행을 찾아내고 12행 중 11행을 맞게 불렀습니다. recall과 정확도와 baseline을 구하세요.

<details><summary>정답</summary>

1. w = 15이고 b = 20이라서 추측은 20과 35이고 빗나간 값은 19와 32입니다. 오차는 (361 + 1024) / 2 = 692.5로 5보다 커집니다. 걸음이 바닥을 멀리 지나쳤기 때문입니다.
2. 0.2입니다. 0.97, 1.0, 1.0이 나옵니다. 앞에 붙은 글자는 그대로 0.7/0.5/0.3입니다.
3. recall은 6 / 8 = 0.75이고 정확도는 17 / 20 = 0.85이며 baseline은 12 / 20 = 0.60입니다.

사이트 미션: 머물지 않습니다. 두 구름이 겹쳐서 정확도가 0.75로 내려갑니다. 찍기는 그대로 0.50입니다.

</details>
