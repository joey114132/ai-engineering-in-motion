# 벡터와 행렬 (Vectors and Matrices)

> 행렬이 모든 점을 어떻게 옮기는지 보고 행렬이 돌리지 않는 방향을 찾아봅니다.

**유형:** 만들기   **선수 지식:** 고등학교 수준 대수, Python 기초   **시간:** 약 15분

![벡터와 행렬 (Vectors and Matrices) 표지 그림](../assets/cover.jpg)

*AI로 만든 그림 (Z-Image Turbo)*

## 쉽게 말하면

행렬(matrix)은 판 위의 모든 점을 한꺼번에 옮기는 규칙이에요. 고무판 한가운데를 핀으로 꽂고 서로 반대쪽 모서리 둘을 바깥으로 잡아당겨 보세요. 핀에서 판 위의 한 점까지 그은 화살표는 그 점을 따라 움직여요.

화살표는 대부분 당기는 쪽으로 기울어요. 기울지 않는 화살표는 두 종류뿐이에요. 당기는 방향의 화살표는 길어지기만 하고 그와 직각인 화살표는 그대로 있어요. 이렇게 자기 직선 위에 남는 화살표를 고유벡터(eigenvector)라고 해요.

## 핵심 용어

- **Vector**: 벡터입니다. 점의 위치나 AI 모델이 낱말 하나에 쓰는 숫자처럼 숫자를 한 줄로 늘어놓은 것입니다. 숫자가 2개이면 (0, 0)에서 그 점까지 가는 화살표로 그릴 수 있습니다.
- **Matrix**: 행렬입니다. 숫자를 가로세로로 늘어놓은 표입니다. 벡터를 넣으면 늘 같은 규칙으로 다른 벡터를 내놓습니다. 가로줄은 행, 세로줄은 열이라고 합니다.
- **Eigenvector**: 고유벡터입니다. 행렬을 거쳐도 기울지 않는 화살표입니다. 길이는 바뀔 수 있지만 원래 직선 위에 남습니다.
- **Eigenvalue**: 고유값입니다. 고유벡터가 몇 배로 길어지는지입니다. 2이면 두 배, 1이면 그대로이고 음수이면 반대쪽으로 뒤집힙니다.
- **Determinant**: 행렬식입니다. 넓이가 몇 배가 되는지입니다. 2이면 두 배이고 0이면 판이 납작하게 눌린 것입니다.

## 문제

신경망(neural network)은 층(layer)이라는 단계를 거치며 숫자를 새 숫자로 바꿉니다. 여기서는 층 하나가 행렬입니다. 입력을 하나씩 다 넣어 보지 않고 그 행렬이 무엇을 하는지 알 수 있을까요?

## 개념

행렬이 화살표에 하는 일이 곧 층이 데이터에 하는 일입니다.

[![행렬이 격자를 한 대각선 방향으로 잡아당기는 영상](../assets/clip.gif)](../assets/clip.mp4)

*핀으로 고정한 격자를 한 대각선 방향으로 잡아당깁니다. 당기는 방향에 놓인 초록 화살표는 길어지기만 하고 파란 화살표는 기웁니다.*

행렬에 벡터를 곱할 때는 한 행을 골라 벡터와 같은 자리 숫자끼리 곱한 다음 더합니다. 행 하나에서 숫자 하나가 나옵니다.

```text
행렬 A          벡터
1.5  0.5        (1, 0)
0.5  1.5

1행: 1.5 x 1 + 0.5 x 0 = 1.5
2행: 0.5 x 1 + 1.5 x 0 = 0.5
결과: (1.5, 0.5)
```

![층이 입력 벡터에 행렬 하나를 적용하는 흐름](../assets/diagram-layer-flow.gif)

*방금 한 계산입니다. Input vector(입력 벡터, 파랑)가 Matrix A(행렬 A, 보라)를 지나 Output vector(출력 벡터, 초록)가 됩니다.*

이번에는 대각선 화살표 두 개를 넣어 보고 (1, 0)에는 `A`를 여러 번 곱해 봅니다.

```text
(1, 1)  -> (2, 2)   2배로 길어짐
(1, -1) -> (1, -1)  그대로

(1, 0) -> (1.5, 0.5) -> (2.5, 1.5)
       -> (4.5, 3.5)
```

대각선 화살표 두 개는 고유벡터이고 고유값은 각각 2와 1입니다. 마지막 화살표는 곱할 때마다 (1, 1) 방향에 가까워집니다.

![두 방향의 화살표는 기울지 않는다](../assets/diagram-eigen-cases.gif)

*Along the pull(당기는 방향, 초록)과 Other diagonal(다른 대각선, 노랑)은 기울지 않습니다. Any other arrow(그 밖의 화살표, 빨강)는 기웁니다.*

![입력 방향에 따른 회전과 늘어남](../assets/fig-turn-and-stretch.gif)

*가로축은 화살표의 방향(input arrow direction)입니다. 45도와 135도에서는 돌아간 각도(왼쪽, 파랑)가 0이고 늘어난 배수(오른쪽, 주황)는 각각 가장 크고 가장 작습니다.*

<details><summary>The math (optional)</summary>

고유벡터 `v`와 고유값 `λ`(람다)는 `Av = λv`를 만족합니다.

행이 (a, b)와 (c, d)인 행렬의 고유값은 `λ² - (a+d)λ + (ad - bc) = 0`의 해입니다. `A`에서는 `λ² - 3λ + 2 = 0`이므로 `λ`는 2와 1입니다.

행렬식은 `ad - bc`입니다. `A`에서는 1.5 x 1.5 - 0.5 x 0.5 = 2이므로 한 변이 1인 정사각형의 넓이가 2로 커집니다.

</details>

## 만들기

코드도 같은 계산을 합니다. 코드에서는 `A`를 `[[1.5, 0.5], [0.5, 1.5]]`로 씁니다. 안쪽 대괄호 하나가 한 행입니다.

`B`를 먼저 하고 `A`를 나중에 하는 것은 `matmul(A, B)`입니다. `A(Bx)`처럼 벡터 바로 옆의 행렬이 먼저 작용하기 때문입니다.

```python
def matvec(A, x):  # A, [1, 0] -> [1.5, 0.5]
    if any(len(row) != len(x) for row in A):  # the sizes must fit
        raise ValueError(f"shape mismatch: a matrix with {len(A[0])} columns cannot act on a vector of length {len(x)}")
    return [dot(row, x) for row in A]  # dot: multiply matching numbers, then add

def matmul(A, B):  # A, [[2, 0], [0, 1]] -> [[3, 0.5], [1, 1.5]]
    cols = [matvec(A, [row[j] for row in B]) for j in range(len(B[0]))]
    return [[col[i] for col in cols] for i in range(len(A))]
```

3행 2열 행렬에는 숫자가 2개인 벡터를 넣습니다. 열마다 숫자가 하나씩 필요합니다. 결과는 행마다 하나씩 모두 3개입니다.

`eig2()`는 고유값마다 길이 1인 고유벡터를 찾습니다. 90도 돌리기만 하는 행렬에는 기울지 않는 방향이 하나도 없어서 오류를 냅니다.

```python
# eig2(A) -> 2 with [0.707, 0.707], and 1 with [0.707, -0.707]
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

1. (1, 0), (0, 1), (1, 1)에 `[[2, 0], [0, 1]]`을 손으로 곱해 보세요. 기우는 화살표는 어느 것인가요?
2. `B = [[0, -1], [1, 0]]`입니다. (1, 0)에 `B`를 먼저 곱하고 이 레슨의 `A`를 곱해 보세요. 순서를 바꿔도 같은 곳에 도착하나요?
3. (1, 1)에 `B`를 곱해 보세요. `B`에는 왜 고유벡터가 없을까요?

<details><summary>정답</summary>

1. 차례로 (2, 0), (0, 1), (2, 1)이 됩니다. (1, 1)만 기울고 나머지 둘은 고유벡터입니다.
2. 다른 곳에 도착합니다. `B` 다음에 `A`를 곱하면 (0.5, 1.5)이고 `A` 다음에 `B`를 곱하면 (-0.5, 1.5)입니다. 곱하는 순서가 중요합니다.
3. (-1, 1)이 됩니다. `B`는 모든 화살표를 90도씩 돌리기 때문에 원래 직선에 남는 화살표가 없습니다.

사이트 미션: (1, 0)과 (0, 1)이고 고유값은 각각 1과 2입니다. (1, 1)은 (1, 2)가 되어 기웁니다.

</details>
