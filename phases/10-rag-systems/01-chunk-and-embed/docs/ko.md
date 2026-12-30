# 청크 나누기와 임베딩 (Chunk and Embed)

> 문서를 검색이 맞춰 볼 수 있는 조각으로 자르고 조각마다 숫자 목록으로 바꿔 봅니다.

**유형:** 만들기   **선수 지식:** 파이썬 기초   **시간:** 약 15분

![청크 나누기와 임베딩 (Chunk and Embed) 표지 그림](../assets/cover.jpg)

*AI로 만든 그림 (Z-Image Turbo)*

## 쉽게 말하면

RAG는 내 파일에서 답을 찾아 오므로 파일을 먼저 chunk라는 작은 조각으로 잘라요. 교과서를 색인 카드에 옮겨 적고 질문과 가장 잘 맞는 카드를 고른다고 생각해 보세요.

카드가 문장 한가운데에서 끝나면 답이 두 카드로 갈라져서 어느 카드도 질문과 잘 맞지 않아요. 문장이 끝나는 곳에서 자르면 답이 카드 한 장에 그대로 남아요.

## 핵심 용어

- **Chunk**: 문서에서 잘라 낸 짧은 조각입니다. 질문과 비교하기 쉽고 prompt에 넣을 수 있을 만큼 작습니다.
- **Overlap**: 이웃한 고정 길이 chunk가 함께 가지는 글입니다. 자르는 자리 근처의 문장이 한쪽에는 온전히 남을 수 있습니다.
- **Embedding**: 글 하나를 나타내는 숫자 목록입니다. 비슷한 낱말을 가진 글은 비슷한 목록이 됩니다.
- **Cosine similarity**: 두 embedding이 같은 쪽을 얼마나 가리키는지 나타내는 점수입니다. 1에 가까우면 비슷하고 0에 가까우면 관련이 없습니다.

## 문제

PDF에서 뽑은 글은 낱말 가운데에서 줄이 바뀌어 있고 질문에는 답이 들어 있는 조각 하나가 필요합니다. 글자 수를 정해 놓고 자르면 문장이 갈라지는 곳이 생깁니다. 갈라진 문장은 점수가 낮아서 정작 맞는 조각이 질 수 있습니다.

## 개념

검색은 정리와 chunk 나누기가 남겨 준 것만 찾을 수 있습니다.

```text
질문에서 세는 낱말:
book, member, borrow

문장 단위 chunk, 낱말 6개:
member borrow six book three week
겹치는 낱말: 3개
점수 = 3 / (sqrt(3) x sqrt(6)) = 0.71

고정 길이 chunk, "Members" 뒤에서 잘림:
borrow six book three week
late book cost ten cent day
"member"는 잃고 "book"은 두 번 나옴
겹침: borrow 1 + book 2 = 3
크기: 한 번씩 나온 낱말 9개, book 2번
9 x 1 + 2 x 2 = 13
점수 = 3 / (sqrt(3) x sqrt(13)) = 0.48
```

[![같은 글을 두 방식으로 자르고 점수 막대가 자라는 영상](../assets/clip.gif)](../assets/clip.mp4)

*주황색은 고정 길이(fixed size) chunk로 문장 둘이 갈라집니다. 초록색은 문장 단위(whole sentences) chunk로 하나도 갈라지지 않고 점수가 더 높습니다.*

![원본 파일에서 vector까지의 흐름](../assets/diagram-file-to-vectors.gif)

*원본 파일(Raw file, 회색)이 깨끗한 글(Clean text, 파란색), chunk(노란색), vector(초록색)로 바뀝니다.*

![고정 길이와 문장 단위 비교](../assets/diagram-two-cuts.gif)

*같은 글을 똑같이 chunk 4개로 잘라도 고정 길이는 문장 2개를 가르고(빨간색, cut은 갈라졌다는 뜻) 문장 단위는 하나도 가르지 않습니다(초록색).*

![chunk마다 질문과의 점수](../assets/fig-chunk-scores.gif)

*초록색이 가장 높은 chunk입니다. 고정 길이에서 0.48이고 문장 단위에서 0.71입니다.*

<details><summary>The math (optional)</summary>

낱말마다 `crc32`로 64개 칸 중 하나를 골라 거기에 1을 더합니다. vector의 길이는 `sqrt(제곱의 합)`입니다. 이 길이로 나누면 길이가 1인 vector가 되어서 두 vector의 내적이 곧 cosine similarity입니다.

</details>

## 만들기

`clean`은 줄 끝에서 끊긴 낱말을 다시 잇습니다(원래 있던 붙임표도 지웁니다). `fixed_chunks`는 문장이 어디서 끝나는지 보지 않고 자릅니다. `sentence_chunks`는 다음 문장이 들어가지 않을 때까지 문장을 통째로 묶습니다.

```python
def clean(text):
    return re.sub(r"\s*\n\s*", " ", re.sub(r"-\n(\w)", r"\1", text)).strip()

# 229 characters, size 75, overlap 15
# -> 0-75, 60-135, 120-195, 180-229
def fixed_chunks(text, size, overlap):
    out, i = [], 0
    while True:
        j = min(i + size, len(text))
        out.append((i, j))
        if j == len(text):
            return out
        i += size - overlap  # 75 - 15 = 60 further each time
```

`embed`는 낱말마다 해시로 칸을 고르고 vector 길이를 1로 맞춥니다. 그러면 `cosine`은 단순한 내적입니다.

```python
# embed("late books") -> 0.71 in two of the 64 slots, 0 elsewhere
def embed(text, dim=64):
    v = [0.0] * dim
    for w in re.findall(r"[a-z]+", text.lower()):
        if w not in STOP:  # skip words like "the" and "how"
            v[zlib.crc32(w.rstrip("s").encode()) % dim] += 1
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]  # scaled to length 1
```

```bash
cd ai-engineering-in-motion
python3 -m pytest phases/10-rag-systems/01-chunk-and-embed -q
python3 phases/10-rag-systems/01-chunk-and-embed/code/main.py
```

## 실제 도구로 보기

실제 embedding 모델은 같은 낱말이 아니라 뜻을 이해합니다. `SentenceTransformer(...).encode(texts, normalize_embeddings=True)`가 그 예입니다. 점수를 `embed`와 비교해 보고 불러오기 단계에는 pypdf를 써 보세요.

Sources: [pypdf](https://pypdf.readthedocs.io/en/stable/), [Sentence Transformers](https://www.sbert.net/), [MTEB](https://arxiv.org/abs/2210.07316).

## 결과물

`outputs/skill-chunk-check.md`는 chunker가 자른 자리를 살펴보고 갈라진 문장을 세어 줍니다.

## 연습 문제

1. 글이 100자입니다. 크기 40과 overlap 10으로 자르면 각 chunk는 어디서 시작해 어디서 끝납니까?
2. `code/main.py`에서 질문 `how many books can a member borrow`를 연체료를 묻는 `what do late books cost`로 바꾸세요. 이제 어느 방식이 이기고 왜 그렇습니까?
3. `embed`에서 "dog bites man"과 "man bites dog"는 왜 같은 vector를 받습니까?

<details><summary>정답</summary>

1. 0~40, 30~70, 60~100입니다. 시작점이 매번 40 - 10 = 30씩 옮겨 갑니다.
2. 고정 길이가 0.52 대 0.48로 이깁니다. 이번에는 두 chunk에 모두 답 문장이 온전히 들어 있고 고정 길이 chunk에는 "books"가 두 번 나와 점수가 올라갑니다.
3. 낱말마다 자기 칸에 1을 더할 뿐입니다. 두 글은 낱말 세 개가 같으므로 순서는 흔적이 남지 않습니다.

사이트 미션: 30에서는 chunk 5개에 여전히 문장 2개가 갈라집니다. 60에서는 가장 긴 문장도 겹치는 부분에 들어가서 하나도 갈라지지 않지만 저장하고 검색할 chunk가 12개로 늘어납니다.

</details>
