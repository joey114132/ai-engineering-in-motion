# 한꺼번에 계산하는 배열 (Arrays That Think in Bulk)

> 숫자 표 전체에 연산 하나를 한 번에 적용하는 법과 그것을 가능하게 하는 shape 규칙을 배웁니다.

**유형:** 만들기   **선수 지식:** 벡터와 행렬   **시간:** 약 15분

![한꺼번에 계산하는 배열 (Arrays That Think in Bulk) 표지 그림](../assets/cover.jpg)

*AI로 만든 그림 (Z-Image Turbo)*

## 쉽게 말하면

선생님이 반 전체의 점수를 고치는 일을 떠올려 보세요. 점수마다 손으로 다시 계산하지 않고 "모두에게서 반 평균을 빼요"라고 한 번 말해요. 그 지시 하나가 모든 줄에 적용돼요.

배열도 같아요. 표 전체에 대한 지시를 한 번 주면 라이브러리가 모든 행에 되풀이해서 직접 쓴 반복문보다 훨씬 빨라요.

## 핵심 용어

- **Shape**: 숫자 격자의 행과 열 등이 몇 개인지를 (6, 2)처럼 묶음으로 적은 것입니다.
- **Array**: 같은 종류의 숫자를 정해진 shape의 격자로 늘어놓은 덩어리입니다.
- **Broadcasting**: 작은 배열을 큰 배열에 맞춰 늘려서 함께 계산하게 하는 것입니다.
- **Standardize**: 열마다 평균은 0, 퍼짐(spread)은 1로 맞추는 것입니다. 퍼짐은 값이 평균에서 보통 얼마나 떨어져 있는지입니다.
- **Axis**: 연산이 진행되는 방향입니다. axis 0은 행을 따라 내려가며 열마다 결과를 하나씩 냅니다.
- **NumPy**: 이 레슨에서 배열을 다루는 Python 라이브러리입니다. 코드에서는 np라고 부릅니다.

## 문제

이메일 여섯 통이 길이와 링크 수 두 숫자로 적혀 있습니다. 아래 첫 행인 이메일 0과 가장 비슷한 것을 찾으려고 합니다. 길이는 수백이고 링크는 한 자리 수인데 어느 숫자가 결과를 정할까요?

```python
# six emails: [length in words, number of links]
X = np.array([[120, 1], [125, 9], [190, 1], [300, 4], [360, 6], [450, 7]], dtype=float)
```

## 개념

비슷하다는 것은 거리가 가깝다는 뜻입니다. 거리는 차이를 각각 제곱해 더한 다음 제곱근을 구합니다.

```text
퍼짐: 길이 122.7, 링크 2.98
이메일 0과 1: 길이 차이 5, 링크 차이 8
  원래 거리    sqrt(25 + 64)  = 9.4    가장 가까움
  표준화 거리  5/122.7 = 0.04, 8/2.98 = 2.68  -> 2.68
이메일 0과 2: 길이 차이 70, 링크 차이 0
  원래 거리    sqrt(4900 + 0) = 70
  표준화 거리  70/122.7 = 0.57, 0/2.98 = 0    -> 0.57  가장 가까움
```

[![원래 단위에서 표준화한 단위로 옮겨 가는 점 여섯 개](../assets/clip.gif)](../assets/clip.mp4)

*열마다 크기를 맞추면 이메일 0과 가장 가까운 이웃이 이메일 1에서 이메일 2로 바뀝니다.*

![평균 행 하나를 모든 행에 쓰는 흐름](../assets/diagram-stretch-mean.gif)

*평균 행 하나를 모든 행에 똑같이 씁니다. 실제로 복사하지는 않습니다.*

![브로드캐스팅 규칙](../assets/diagram-broadcast-rule.gif)

*크기는 같거나 1이어야 하며 오른쪽부터 확인합니다.*

![표준화 전후의 거리](../assets/fig-nearest-before-after.gif)

*원래 거리는 길이를 따라가고 표준화한 거리는 두 열을 모두 반영합니다.*

<details><summary>The math (optional)</summary>

길이의 평균은 1545 / 6 = 257.5이고 링크 수의 평균은 28 / 6 = 4.67입니다. 퍼짐(표준편차)은 길이가 122.7이고 링크가 2.98입니다.

원래 단위로 이메일 0에서 이메일 1까지는 √(5² + 8²) = 9.43이고 이메일 2까지는 70이라서 길이가 이깁니다. 표준화하면 각각 2.68과 0.57입니다. 링크 수 차이 8개가 이제 퍼짐의 2.7배가 되기 때문입니다.

</details>

## 만들기

`broadcast_shape`는 shape를 마지막 숫자부터 거꾸로 비교합니다. 크기 쌍은 서로 같거나 한쪽이 1이어야 합니다. 왼쪽에 없는 크기는 1로 칩니다.
그래서 `(6, 2)`는 숫자 2개짜리 한 행인 `(2,)`와는 맞지만 `(6,)`과는 맞지 않습니다.

`np`는 NumPy이고 `pip install numpy`로 설치합니다. `axis=0`은 열마다 평균을 하나씩 냅니다.

```python
def standardize(X):
    # axis=0 goes down the rows: one mean and one spread (std) per column
    return (X - X.mean(axis=0)) / X.std(axis=0)
```

`standardize_loop`는 같은 일을 느린 Python 반복문으로 합니다. `pairwise`는 `X`를 자기 자신에 맞춰 늘려 6 × 6개의 거리를 한 번에 구합니다.

```bash
cd ai-engineering-roadmap-guide
python3 -m pytest phases/03-python-for-ai/01-arrays-that-think-in-bulk -q
python3 phases/03-python-for-ai/01-arrays-that-think-in-bulk/code/main.py
```

## 실제 도구로 보기

NumPy는 `np.broadcast_shapes`로 shape를 확인합니다. `axis=1`로 평균을 내면 shape가 (6,)이 되어 (6, 2)와 맞지 않습니다.
열 평균이 필요하면 `axis=0`을 쓰세요. 행 평균이 필요하면 `keepdims=True`를 더해 shape를 (6, 1)로 남기세요.

Sources: [NumPy broadcasting](https://numpy.org/doc/stable/user/basics.broadcasting.html),
[numpy.broadcast_shapes](https://numpy.org/doc/stable/reference/generated/numpy.broadcast_shapes.html).

## 결과물

`outputs/skill-shape-check.md`는 배열 코드에서 shape와 axis의 실수를 찾아 조용히 틀린 숫자가 나오기 전에 잡아 줍니다.

## 연습 문제

1. `np.ones((5, 1, 3)) + np.ones((4, 1))`의 shape를 예측하고 확인하세요.
2. `standardize`의 `axis=0` 두 곳을 `axis=1, keepdims=True`로 바꾸고 `code/main.py` 끝에 `print(standardize(X))`를 더해 실행하세요. 무엇이 잘못되었나요?
3. `X`에 세 번째 열을 더해서 이메일 0의 가장 가까운 이웃이 바뀌는지 보세요.
