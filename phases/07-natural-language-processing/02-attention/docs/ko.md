# 어텐션 (Attention)

> 모든 낱말이 다른 모든 낱말을 보고 무엇이 중요한지 정하게 합니다.

**유형:** 만들기   **선수 지식:** 토큰과 임베딩, 시퀀스 속의 기억   **시간:** 약 15분

![어텐션 (Attention) 표지 그림](../assets/cover.jpg)

*AI로 만든 그림 (Z-Image Turbo)*

## 쉽게 말하면

글을 읽으면서 낱말마다 그것을 설명해 주는 앞쪽 낱말들을 돌아본다고 해 봐요. 모두 똑같이 보지는 않아요. 어떤 낱말은 오래 보고 어떤 낱말은 슬쩍만 봐요.

어텐션은 이것을 숫자로 해요. 낱말마다 질문을 하나 던지고 모든 낱말을 답으로 채점한 다음 가장 잘 맞는 쪽으로 기운 섞음을 가져와요.

## 핵심 용어

- **Query**: 한 token이 무엇을 찾는지 나타내는 vector입니다.
- **Key**: token이 무엇을 내놓는지 나타내며 query와 맞춰 보는 vector입니다.
- **Value**: token이 골라졌을 때 넘겨주는 내용입니다.
- **Attention**: key가 query와 얼마나 맞는지로 가중치를 준 value의 섞음입니다.
- **Transformer**: attention과 작은 feed-forward 층을 가진 블록을 쌓은 구조입니다.

## 문제

recurrent network는 기억을 한 걸음씩 넘기므로 먼 낱말은 흐려집니다. 긴 문장을 읽을 때 낱말이 아무리 멀리 있어도 그것을 설명하는 낱말에 바로 닿으려면 어떻게 해야 할까요?

## 개념

attention은 모든 key를 query와 채점하고 점수를 합이 1인 가중치로 바꿔서 value의 가중 섞음을 돌려줍니다.

```text
query가 cat을 가리키고 scale은 3
점수 = 3 x (낱말과 이루는 각도의 cosine)

cat:   3 x 1.00 = 3.00   e^3.00 = 20.1
dog:   3 x 0.82 = 2.46   e^2.46 = 11.7
bird:  3 x 0.34 = 1.02   e^1.02 = 2.8
mat, sofa, bed 합쳐서:            0.5
합: 20.1 + 11.7 + 2.8 + 0.5 = 35.1

가중치 (모두 더하면 1)
cat:   20.1 / 35.1 = 0.57
dog:   11.7 / 35.1 = 0.33
bird:   2.8 / 35.1 = 0.08
답: cat의 value 0.57, dog의 value 0.33 ...
```

[![query가 고리를 따라 돌고 가중치가 따라가는 영상](../assets/clip.gif)](../assets/clip.mp4)

*파란 점은 낱말이고 검은 화살표는 query입니다. 주황색 선이 굵고 막대가 길수록 가중치가 큽니다.*

![점수 내기, softmax, 섞기](../assets/diagram-attention-steps.gif)

*점수(Score, 파란색), softmax(보라색), 섞기(Mix, 초록색)를 query마다 한 번씩 합니다.*

![transformer 블록은 attention과 feed-forward 층을 더한다](../assets/diagram-transformer-block.gif)

*attention(보라색)과 feed-forward 층(주황색)은 결과를 각자의 입력에 다시 더합니다(add input back).*

![세 가지 scale의 가중치와 크기에 따른 점수 분산](../assets/fig-scale-and-variance.gif)

*왼쪽은 scale 1(파란색), 3(주황색), 20(초록색)입니다. 오른쪽에서 원래 점수(raw score, 주황색)는 vector가 커질수록 퍼지고 √d로 나눈 점수(파란색)는 그대로입니다.*

<details><summary>The math (optional)</summary>

`attention(Q, K, V) = softmax(Q Kᵀ / √d) V`입니다. `Q Kᵀ`에는 모든 점수가 한 줄에 query 하나씩 들어 있고 `d`는 vector의 크기입니다.

크기 64인 무작위 vector의 원래 점수는 분산이 64 근처이고 √64 = 8로 나누면 약 1로 돌아옵니다. causal mask는 미래 위치에 -1e9 점수를 줘서 가중치가 0이 되게 합니다.

</details>

## 만들기

점수를 내고 가리고 softmax를 하고 섞습니다. 블록은 attention과 feed-forward 층을 각각 입력에 다시 더합니다.

```python
# attention(query(0)[None], K, K, scale=3.0)[1]
# -> cat 0.57, dog 0.33, bird 0.08, the rest near 0
def attention(Q, K, V, scale=None, mask=None):
    s = (1 / np.sqrt(Q.shape[-1]) if scale is None else scale) * Q @ K.T
    if mask is not None:
        s = np.where(mask, s, -1e9)  # a hidden word ends up with weight 0
    w = softmax(s)                   # each row adds up to 1
    return w @ V, w                  # the mix, and the weights

# x: 4 words of 8 numbers -> 4 new rows of 8 numbers
def block(x, P):
    a, _ = attention(x @ P["Wq"], x @ P["Wk"], x @ P["Wv"], mask=causal_mask(len(x)))
    x = x + a @ P["Wo"]
    return x + np.maximum(x @ P["W1"], 0) @ P["W2"]
```

```bash
cd ai-engineering-in-motion
python3 -m pytest phases/07-natural-language-processing/02-attention -q
python3 phases/07-natural-language-processing/02-attention/code/main.py
```

## 실제 도구로 보기

PyTorch의 `torch.nn.MultiheadAttention`은 attention head 여러 개를 나란히 돌립니다. 무작위 tensor를 넣고 출력 모양을 `block`과 비교해 보세요.

Sources: [Attention Is All You Need](https://arxiv.org/abs/1706.03762),
[Bahdanau attention](https://arxiv.org/abs/1409.0473),
[PyTorch MultiheadAttention](https://pytorch.org/docs/stable/generated/torch.nn.MultiheadAttention.html).

## 결과물

`outputs/skill-attention-debug.md`는 transformer가 이상하게 굴 때 가중치와 mask와 위치를 점검하는 순서를 안내합니다.

## 연습 문제

1. 낱말 세 개의 e^점수가 30, 15, 5입니다. 가중치는 각각 얼마입니까?
2. causal mask가 있으면 낱말 네 개 중 두 번째는 어느 낱말을 볼 수 있습니까? `block`에 mask가 없으면 학습에서 무엇이 잘못됩니까?
3. `x = np.random.rand(4, 8)`과 `P = init_block(8)`을 만들고 `x[::-1]`로 행을 거꾸로 놓으세요. 왜 `attention(x, x, x)`의 행은 자리만 바뀌고 `block(x, P)`는 숫자까지 바뀝니까?

<details><summary>정답</summary>

1. 합이 50이므로 0.6, 0.3, 0.1입니다.
2. 첫 번째와 두 번째입니다. mask가 없으면 낱말마다 바로 다음 낱말까지 봅니다. 그 다음 낱말이 바로 모델이 맞혀야 할 정답입니다.
3. `attention`은 순서를 모르므로 행마다 전과 똑같은 행들을 만납니다. `block`에서는 mask 때문에 자기 위쪽 행만 보는데 그 행들이 달라졌습니다. `main.py` 끝에 더해서 확인하세요.

   ```python
   x, P = np.random.rand(4, 8), init_block(8)
   y = x[::-1]
   a, b = attention(x, x, x)[0], attention(y, y, y)[0]
   print(np.allclose(a[::-1], b))  # True
   c, d = block(x, P), block(y, P)
   print(np.allclose(c[::-1], d))  # False
   ```

사이트 미션: scale 20에서는 cat이 0.97, dog가 0.03입니다. scale 0에서는 모든 점수가 0이라 낱말 여섯 개가 모두 0.17입니다.

</details>
