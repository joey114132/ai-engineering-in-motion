# 벡터와 행렬 (Vectors and Matrices)

> 행렬이 모든 점을 어떻게 옮기는지 보고 행렬이 돌리지 않는 방향을 찾아봅니다.

**유형:** 만들기   **선수 지식:** 고등학교 수준 대수, Python 기초   **시간:** 약 15분

![벡터와 행렬 (Vectors and Matrices) 표지 그림](../assets/cover.jpg)

*AI로 만든 그림 (Z-Image Turbo)*

## 쉽게 말하면

행렬(matrix)은 판 위의 모든 점을 한꺼번에 옮기는 규칙이에요. 고무판 한가운데를 핀으로 꽂고 서로 반대쪽 모서리 둘을 바깥으로 잡아당겨 보세요. 핀에서 판 위의 한 점까지 그은 화살표는 그 점을 따라 움직여요.

대부분의 화살표는 길어지면서 당기는 쪽으로 기울어요. 당기는 방향을 똑바로 향한 화살표는 길어지기만 해서 자기 직선 위에 그대로 있어요. 그 화살표가 고유벡터(eigenvector)예요.

## 핵심 용어

- **Vector**: 벡터입니다. 점의 위치나 AI 모델이 낱말 하나에 쓰는 숫자처럼 숫자를 한 줄로 늘어놓은 것입니다.
- **Matrix**: 행렬입니다. 숫자를 가로세로로 늘어놓은 표입니다. 벡터를 넣으면 늘 같은 규칙으로 다른 벡터를 내놓습니다.
- **Eigenvector**: 고유벡터입니다. 행렬이 늘리기만 하는 방향이라서 화살표가 돌아가지 않고 같은 직선 위에 나옵니다.
- **Eigenvalue**: 고유값입니다. 고유벡터가 몇 배로 길어져 나오는지입니다. 음수이면 방향도 뒤집힙니다.
- **Determinant**: 행렬식입니다. 행렬이 넓이를 몇 배로 바꾸는지입니다. 0이면 판이 납작하게 눌린 것입니다.

## 문제

신경망(neural network)은 층(layer)이라는 단계를 거치며 숫자를 새 숫자로 바꿉니다. 여기서는 층 하나가 행렬입니다. 입력을 하나씩 다 넣어 보지 않고 그 행렬이 무엇을 하는지 알 수 있을까요?

## 개념

행렬이 화살표에 하는 일이 곧 층이 데이터에 하는 일입니다.

[![행렬이 격자를 한 대각선 방향으로 잡아당기는 영상](../assets/clip.gif)](../assets/clip.mp4)

*핀으로 고정한 격자를 한 대각선 방향으로 잡아당깁니다. 초록은 길어지기만 하고 파랑은 기웁니다.*

![층이 입력 벡터에 행렬 하나를 적용하는 흐름](../assets/diagram-layer-flow.gif)

*행렬 하나가 들어오는 모든 벡터에 작용합니다.*

![두 방향의 화살표는 기울지 않는다](../assets/diagram-eigen-cases.gif)

*두 방향의 화살표만 기울지 않습니다.*

![입력 방향에 따른 회전과 늘어남](../assets/fig-turn-and-stretch.gif)

*회전은 정확히 두 방향에서 0이고 그 방향에서 늘어남이 가장 크거나 가장 작습니다.*

<details><summary>The math (optional)</summary>

행렬과 벡터의 곱은 `Ax`입니다. `B`를 먼저 적용하고 `A`를 나중에 적용하는 것은 행렬 `AB` 하나와 같고 `AB`는 `BA`와 다릅니다. 고유벡터는 `Av = λv`를 만족합니다.

성분이 a, b, c, d인 2행 2열 행렬의 고유값은 `λ² - (a+d)λ + (ad - bc) = 0`의 해입니다. 여기서 `A = [[1.5, 0.5], [0.5, 1.5]]`(안쪽 대괄호 하나가 한 행)이므로 `λ² - 3λ + 2 = 0`에서 `λ = 2`와 `λ = 1`이 나오고 고유벡터는 (1, 1)과 (1, -1) 방향입니다.

화살표 (1, 0)은 두 직선 어디에도 없습니다. (1.5, 0.5)로 가서 18.4도 돌아갑니다. 행렬식은 2 곱하기 1이라 2이고 단위 정사각형은 넓이 2가 됩니다. `A`를 반복하면 두 직선을 벗어난 화살표는 (1, 1) 쪽으로 기웁니다.

</details>

## 만들기

출력 숫자 하나는 행 하나와 벡터의 내적(dot)입니다. 같은 자리의 숫자끼리 곱한 다음 모두 더합니다.

```python
A = [[1.5, 0.5], [0.5, 1.5]]  # each inner bracket is one row
[1.5 * 1 + 0.5 * 0, 0.5 * 1 + 1.5 * 0]  # A times [1, 0] gives [1.5, 0.5]
# A again gives [2.5, 1.5], and again [4.5, 3.5]
```

`A`를 거듭 곱하면 (1, 0)은 (1, 1) 방향에 점점 가까워집니다. `B`를 먼저 하고 `A`를 나중에 하는 것은 `matmul(A, B)`입니다. `A(Bx)`처럼 벡터 바로 옆의 행렬이 먼저 작용하기 때문입니다.

```python
def matvec(A, x):
    return [dot(row, x) for row in A]

def matmul(A, B):
    cols = [matvec(A, [row[j] for row in B]) for j in range(len(B[0]))]
    return [[col[i] for col in cols] for i in range(len(A))]
```

3행 2열 행렬은 길이 2인 벡터를 길이 3으로 바꿉니다. 길이가 안 맞으면 shape 오류를 냅니다.

`eig2()`는 고유값마다 길이 1인 고유벡터를 찾습니다. 90도 돌리기만 하는 행렬에는 기울지 않는 방향이 하나도 없어서 오류를 냅니다.

```python
(a, b), (c, d) = A  # the two rows of A
lam = (a + d) / 2 + s * math.sqrt((a + d) ** 2 / 4 - (a * d - b * c))  # s is +1 or -1
v = [b, lam - a]  # solves (A - lam I) v = 0 when b is not zero
```

```bash
cd ai-engineering-roadmap-guide
python3 -m pytest phases/01-mathematics-and-foundations/01-vectors-and-matrices -q
python3 phases/01-mathematics-and-foundations/01-vectors-and-matrices/code/main.py
```

## 실제 도구로 보기

NumPy는 어떤 크기에서도 `A @ x`와 `np.linalg.eig(A)`로 같은 일을 합니다. `eig2`와 달리 고유값을 정렬하지 않고 부호를 뒤집어 돌려줄 수 있습니다.

Sources: [numpy.linalg.eig](https://numpy.org/doc/stable/reference/generated/numpy.linalg.eig.html),
[Mathematics for Machine Learning](https://mml-book.github.io/).

## 결과물

`outputs/skill-matrix-shape-check.md`는 곱의 shape와 순서를 확인하고 행렬이 늘리기만 하는 방향을 찾아 줍니다.

## 연습 문제

1. `[[2, 0], [0, 1]]`을 넣고 `eig2`를 돌리기 전에 고유벡터를 예측하세요.
2. `B = [[2, 0], [0, 1]]`로 `matmul(A, B)`와 `matmul(B, A)`를 비교하세요.
3. `[[0, -1], [1, 0]]`을 넣고 `eig2`가 왜 오류를 내는지 말하세요.
