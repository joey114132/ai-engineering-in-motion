# Autograd와 GPU (Autograd and GPUs)

> 모든 gradient를 대신 찾아 주는 기계를 만들고 GPU가 그 계산에 잘 맞는 이유를 봅니다.

**유형:** 만들기   **선수 지식:** 처음부터 만드는 신경망   **시간:** 약 15분

![Autograd와 GPU (Autograd and GPUs) 표지 그림](../assets/cover.jpg)

*AI로 만든 그림 (Z-Image Turbo)*

## 쉽게 말하면

학습에는 모든 weight에 대한 loss의 기울기가 필요해요. 요리하면서 단계마다 적어 둔다고 생각해 보세요. 적어 둔 목록을 거꾸로 읽으면 어떤 재료가 맛을 바꿨는지 알 수 있어요. autograd가 들고 있는 것이 바로 그 기록이에요.

그러면 GPU는 그 기록에 있는 서로 독립인 곱셈 여러 개를 한꺼번에 돌려요. 요리사 수천 명이 있는 주방과 같아요.

## 핵심 용어

- **Gradient**: 입력 하나를 조금 움직였을 때 출력이 얼마나 변하는지입니다.
- **Autograd**: 모든 연산을 기록한 다음 그 기록을 거꾸로 따라가며 모든 gradient를 구하는 코드입니다.
- **Computation graph**: 기록된 단계로 숫자마다 노드가 있고 입력에서 결과로 화살표가 이어집니다.
- **Tensor**: framework가 장치 사이로 옮기는 n차원 숫자 배열입니다.
- **GPU**: 작은 연산 줄이 수천 개 있어서 단순한 연산을 여럿 함께 하도록 만든 칩입니다.

## 문제

새 모델마다 역전파를 손으로 쓰면 느리고 틀리기 쉽습니다. 모델은 또 엄청나게 많은 곱셈을 돌립니다. framework는 어떻게 모든 gradient를 얻으면서도 빠르게 돌 수 있을까요?

## 개념

PyTorch와 TensorFlow는 그래프를 기록하고 거꾸로 따라가며 서로 독립인 곱셈을 GPU에 넘깁니다.

```text
뉴런 하나: out = tanh(w * x + b)
w = 0.8, x = 2, b = -1

앞으로
0.8 x 2 = 1.6
1.6 - 1 = 0.6
tanh(0.6) = 0.537

거꾸로, 출력에서 입력으로
tanh의 기울기: 1 - 0.537 x 0.537 = 0.712
b의 gradient: 0.712
w의 gradient: 0.712 x 2 = 1.42    (x를 곱함)
x의 gradient: 0.712 x 0.8 = 0.57  (w를 곱함)
```

[![값이 그래프를 따라 앞으로 흐른 뒤 gradient가 거꾸로 흐르는 영상](../assets/clip.gif)](../assets/clip.mp4)

*파란 값이 앞으로 가고 이어서 주황 gradient가 되돌아옵니다.*

![autograd는 앞으로 계산한 뒤 거꾸로 따라간다](../assets/diagram-autograd.gif)

*framework가 단계마다 기록하고(보라색) gradient를 돌려주므로(노란색) 역전파를 직접 쓰지 않아도 됩니다.*

![행렬 곱이 서로 독립인 내적들로 나뉜다](../assets/diagram-gpu-parallel.gif)

*내적(dot products, 보라색)은 서로 기다리지 않으므로 하나하나를 각자의 줄(lanes, 초록색)에서 돌릴 수 있습니다.*

![크기에 따른 반복문 행렬 곱과 벡터화 행렬 곱의 시간](../assets/fig-loop-vs-vector.gif)

*벡터화된 한 번의 호출(파란색)이 모든 크기에서 파이썬 반복문(Python loop, 주황색)보다 빠릅니다.*

<details><summary>The math (optional)</summary>

tanh의 기울기는 `1 - out²`입니다. 값이 두 번 쓰이면 두 경로가 더해져서 x = 3에서 `x·x`의 기울기는 6입니다.

64 by 64 행렬 곱은 서로 독립인 내적 64 x 64 = 4096개이고 연산은 `2 × 64³ = 524288`번입니다. 테스트는 각 gradient를 finite difference와 비교합니다.

</details>

## 만들기

연산마다 자기 gradient를 입력에 돌려보내는 작은 함수를 저장합니다.

```python
# Value(0.8) * Value(2.0) -> 1.6
# going back, 0.8 gets 2.0 times the gradient of the result
def __mul__(self, o):
    o = o if isinstance(o, Value) else Value(o)
    out = Value(self.data * o.data, (self, o))
    def back():  # d(ab)/da = b and d(ab)/db = a
        self.grad += o.data * out.grad
        o.grad += self.data * out.grad
    out._back = back
    return out
```

`backward()`는 가운데 노드의 gradient를 0으로 되돌리고 `graph(out)`을 거꾸로 돌면서 각 `_back`을 부릅니다.

```bash
cd ai-engineering-in-motion
python3 -m pytest phases/06-deep-learning/04-autograd-and-gpus -q
python3 phases/06-deep-learning/04-autograd-and-gpus/code/main.py
```

## 실제 도구로 보기

PyTorch는 `loss.backward()`로 TensorFlow는 `tf.GradientTape`로 같은 일을 합니다. 둘 다 GPU에서 돌 수 있습니다. PyTorch에서는 `.to("cuda")`로 데이터를 GPU에 옮겨야 합니다. 같은 숫자로 PyTorch와 `neuron`을 비교해 보세요.

Sources: [PyTorch CUDA notes](https://docs.pytorch.org/docs/stable/notes/cuda.html),
[TensorFlow quickstart](https://www.tensorflow.org/tutorials/quickstart/beginner).

## 결과물

`outputs/skill-autograd-debug.md`는 framework의 gradient를 finite difference와 비교하고 끊어진 그래프를 찾아 줍니다.

## 연습 문제

1. 같은 뉴런에 w = 0.5, x = 1, b = -0.5를 넣고 손으로 계산하세요. 출력과 w, x, b의 gradient를 구하세요. (tanh(0)은 0입니다.)
2. `code/main.py`에서 `out.backward()` 줄을 두 번 이어서 쓰세요. `dw`가 두 배가 됩니까?
3. n by n 행렬 곱에는 내적이 n x n개 있고 연산이 2 x n x n x n번 있습니다. n = 128일 때 둘을 구하세요. 연산은 n = 64일 때의 몇 배입니까?

<details><summary>정답</summary>

1. 합이 0.5 x 1 - 0.5 = 0이라서 출력은 0이고 tanh의 기울기는 1입니다. gradient는 w가 1이고 x가 0.5이고 b가 1입니다.
2. 됩니다. 1.42에서 2.85가 됩니다. PyTorch처럼 부를 때마다 w, x, b에 gradient가 한 번씩 더 쌓입니다. 다시 부르기 전에 0으로 되돌려야 합니다.
3. 내적은 16384개이고 연산은 4194304번으로 8배입니다.

사이트 미션: 12.0이 나오고 3 x 2 x 2 = 12와 같습니다. `class Value` 안에 이 코드를 넣습니다.

```python
    def __pow__(self, n):
        out = Value(self.data ** n,
                    (self,))
        def back():
            self.grad += (
                n * self.data ** (n - 1)
                * out.grad)
        out._back = back
        return out
```

</details>
