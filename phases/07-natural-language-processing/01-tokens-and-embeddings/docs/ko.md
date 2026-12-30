# 토큰과 임베딩 (Tokens and Embeddings)

> 글을 조각과 숫자로 바꾸고 비슷한 낱말이 왜 서로 가까워지는지 봅니다.

**유형:** 만들기   **선수 지식:** 벡터와 행렬, 처음부터 만드는 신경망   **시간:** 약 15분

![토큰과 임베딩 (Tokens and Embeddings) 표지 그림](../assets/cover.jpg)

*AI로 만든 그림 (Z-Image Turbo)*

## 쉽게 말하면

모델은 글자가 아니라 숫자를 읽어요. tokenizer는 긴 낱말 안에서 자주 본 덩어리를 알아보듯 글을 조각으로 자르고 조각마다 번호를 붙여요.

그다음 조각마다 짧은 숫자 목록을 줘요. 비슷한 문장에서 쓰이는 낱말은 비슷한 목록을 받아요. 목록이 어떤 낱말들이 서로 가까이 나오는지에서 만들어지기 때문이에요.

## 핵심 용어

- **Token**: 모델이 보는 글의 한 조각으로 낱말이나 낱말 일부나 글자 하나입니다.
- **Vocabulary**: 모델이 아는 모든 token의 목록으로 token마다 번호가 있습니다.
- **BPE**: byte-pair encoding입니다. 가장 흔한 이웃 쌍을 거듭 이어 붙여 token을 만듭니다.
- **Embedding**: token을 나타내는 짧은 숫자 목록으로 비슷한 token이 가까이 놓이게 배치합니다.
- **Cosine similarity**: 두 vector가 같은 방향을 얼마나 가리키는지를 -1에서 1로 나타낸 값입니다.

## 문제

모델은 낱말을 그대로 받을 수 없고 모든 낱말을 담은 목록도 없습니다. "walker" 같은 낱말은 학습에 한 번도 나오지 않았을 수 있습니다. 새 낱말에서도 뜻을 지키는 숫자로 글을 바꾸려면 어떻게 해야 할까요?

## 개념

모든 language model은 여기서 시작합니다. token은 모델이 무엇을 보는지 정하고 embedding은 무엇을 비슷하다고 여길지 정합니다.

```text
장난감 말뭉치: walking 6번, talking 5번,
walked 4번, talked 4번, talks 3번, walks 2번

쌍 a + l은 모든 낱말에 있음:
6 + 5 + 4 + 4 + 3 + 2 = 24, 가장 많음
쌍 e + d는 walked와 talked에만: 4 + 4 = 8

처음에는 글자 150개
1. a + l 붙이기:    150 - 24 = 126 token
2. al + k 붙이기:   126 - 24 = 102
3. w + alk 붙이기:  102 - 12 = 90
4~7: t + alk, i + n, in + g, e + d
7번 병합한 뒤:      48 token

walking = walk | ing
처음 보는 walker = walk | e | r
```

[![글자가 단계마다 낱말 조각으로 합쳐지는 영상](../assets/clip.gif)](../assets/clip.mp4)

*주황색 글씨(merge는 병합, glue는 붙이기)는 가장 흔한 쌍이고 초록색은 그 쌍이 합쳐진 token입니다. token 수가 150에서 48로 줄어듭니다.*

![글이 token으로 나뉘고 vector로 바뀌는 흐름](../assets/diagram-text-to-vectors.gif)

*글(Text, 파란색)이 token(보라색)으로 나뉘고(split) token마다 vector(초록색)를 받습니다.*

![BPE는 쌍을 세고 하나를 이어 붙이고 되풀이한다](../assets/diagram-bpe-loop.gif)

*이웃한 쌍을 세고(파란색) 가장 흔한 쌍을 붙이고(보라색) 새 token을 목록에 넣습니다(초록색). 이것을 7번 되풀이합니다(repeat 7 times).*

![병합 횟수에 따른 token 수와 낱말 vector 지도](../assets/fig-merges-and-map.gif)

*왼쪽은 병합할수록(number of merges) 줄어드는 token 수입니다. 오른쪽 지도에서 동물(파란색)과 음식(주황색)이 따로 모입니다.*

<details><summary>The math (optional)</summary>

embedding은 서로 2칸 안에 나오는 낱말을 셉니다. 그리고 `max(log(p(w,c) / (p(w) p(c))), 0)`만 남깁니다. 이 값은 두 낱말이 우연보다 자주 만날 때 큽니다. 그다음 SVD로 낱말마다 숫자 2개로 줄입니다. `cat`과 `dog`의 cosine은 0.9보다 크고 `cat`과 `apple`은 0.2보다 작습니다.

</details>

## 만들기

가장 흔한 쌍을 잇고 되풀이한 다음 그 순서를 아무 낱말에나 다시 적용합니다.

```python
# learn_bpe(WORDS, 3) -> (a, l), (al, k), (w, alk)
def learn_bpe(words, n):
    words, merges = {tuple(w): f for w, f in words.items()}, []
    for _ in range(n):
        counts = pair_counts(words)                 # first round: (a, l) 24, (l, k) 24
        merges.append(max(counts, key=counts.get))  # the first top pair wins
        words = {merge(w, merges[-1]): f for w, f in words.items()}
    return merges

# encode("walker", the 7 merges) -> walk, e, r
def encode(word, merges):
    w = tuple(word)
    for pair in merges:
        w = merge(w, pair)
    return w
```

```bash
cd ai-engineering-in-motion
python3 -m pytest phases/07-natural-language-processing/01-tokens-and-embeddings -q
python3 phases/07-natural-language-processing/01-tokens-and-embeddings/code/main.py
```

## 실제 도구로 보기

Hugging Face `tokenizers` 라이브러리는 BPE를 큰 규모로 학습시킵니다. `WORDS`로 학습시키고 `walker`를 어떻게 나누는지 비교해 보세요.

Sources: [Hugging Face tokenizers](https://huggingface.co/docs/tokenizers/index),
[BPE for subword units](https://arxiv.org/abs/1508.07909),
[word2vec](https://arxiv.org/abs/1301.3781).

## 결과물

`outputs/skill-tokenizer-check.md`는 글이 token으로 어떻게 나뉘는지 보여 주고 글자 단위로 부서지는 낱말을 짚어 줍니다.

## 연습 문제

1. 말뭉치에 `low`가 5번, `lower`가 2번 있습니다. 어느 쌍을 먼저 붙이고 token은 몇 개 남습니까? 횟수가 같으면 먼저 만난 쌍을 고릅니다.
2. 위의 병합 일곱 개로 `talker`와 `xyz`를 나누세요. 잃는 글자가 있습니까?
3. `code/main.py`의 맨 끝에 `print(nearest("soup", vocab, E))`를 더하세요. 세 낱말이 모두 음식입니까?

<details><summary>정답</summary>

1. `l` + `o`입니다. 5 + 2 = 7번 나와서 `o` + `w`와 같지만 먼저 만납니다. 글자 5 x 3 + 2 x 5 = 25개가 25 - 7 = 18 token이 됩니다.
2. `talk | e | r`과 `x | y | z`입니다. 병합이 없는 글자는 그대로 token으로 남으므로 잃는 글자가 없습니다.
3. 아닙니다. bread, noon, sweet가 나옵니다. 음식은 bread뿐이지만 "noon"과 "sweet"는 문장에서 음식 낱말 가까이에 나옵니다.

사이트 미션: 8번째 병합이 `walk` + `ing`을 붙이므로 `walking`이 token 하나가 됩니다. `walker`는 그대로 `walk | e | r`입니다.

</details>
