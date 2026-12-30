# 지식 도우미 (A Knowledge Assistant)

> 내 문서에서만 답하고 출처를 밝히고 맞는 내용이 없으면 "not found"라고 말하는 작은 RAG 도우미를 만듭니다.

**유형:** 만들기   **선수 지식:** 18/01 챗봇   **시간:** 약 15분

![지식 도우미 (A Knowledge Assistant) 표지 그림](../assets/cover.jpg)

*AI로 만든 그림 (Z-Image Turbo)*

## 쉽게 말하면

지식 도우미는 기억이 아니라 내가 가진 문서에서 답해요. 사서가 모든 쪽을 작은 쪽지로 자르고 늘어놓은 다음 질문과 낱말이 가장 잘 맞는 쪽지를 고른다고 해 보세요. 답은 그 쪽지에서 읽고 어느 쪽인지도 말해 줘요. 가까운 쪽지가 하나도 없으면 사서는 거기에 없다고 말해요.

## 핵심 용어

- **Chunk**: 문서를 잘라 따로 찾고 읽을 수 있게 만든 짧은 조각입니다.
- **Embedding**: 글을 나타내는 숫자 목록으로 비슷한 글은 비슷한 목록을 갖습니다.
- **Retrieval**: 질문의 embedding과 가장 가까운 embedding을 가진 chunk를 고르는 일입니다.
- **Citation**: 답이 나온 문서와 chunk 번호를 가리키는 표시입니다.
- **Recall at k**: 답이 되는 글이 상위 k개 chunk 안에 들어 있는 질문의 비율입니다.

## 문제

고객은 반품과 배송과 보증과 관리 방법을 묻습니다. 답은 짧은 문서 네 개에 있습니다. 그 문서에서만 답하고 답마다 출처를 보여 주고 문서에 없는 질문은 거절하려면 어떻게 해야 할까요?

## 개념

모델은 retrieval이 건네준 것만 되풀이해야 하므로 chunk의 품질이 답의 품질을 정합니다.

```text
"Where is the serial number?"
chunk warranty#1    점수 0.37
나머지 모든 chunk   점수 0.00
0.37은 하한 0.15보다 높음
답: 그 chunk의 글 + [warranty#1]

"Who won the football match yesterday?"
모든 chunk          점수 0.00
0.00은 0.15보다 낮음
답: not found

시험 질문 여섯 개, 80자로 자를 때
1등 chunk에 답이 있음    3 / 6 = 0.50
상위 3개에 답이 있음     5 / 6 = 0.83
200자로 자를 때
1등 chunk에 답이 있음    6 / 6 = 1.00
```

[![chunk마다 점수 막대가 자라 하나가 뽑히고 엉뚱한 질문에서는 하나도 뽑히지 않는 영상](../assets/clip.gif)](../assets/clip.mp4)

*막대 하나가 chunk 하나의 점수이고 가장 좋은 것이 파란색으로 바뀝니다. 점선은 하한(floor)입니다. 축구 질문에서는 끝에 막대가 하나도 남지 않아서 답은 not found(찾지 못함)입니다.*

![문서가 chunk와 vector를 거쳐 출처 있는 답이 되는 흐름](../assets/diagram-rag-pipeline.gif)

*문서(노란색)를 chunk와 vector(보라색)로 만들고 질문과 가까운 것을 찾아(파란색) 출처를 밝히며 답합니다(초록색).*

![점수 하한이 답과 not found를 가르는 갈림길](../assets/diagram-not-found.gif)

*점수가 하한보다 높으면(Above) 출처 있는 답(초록색)을 하고 낮으면(Below) "not found"(노란색)라고 말합니다.*

![chunk 크기 둘의 recall](../assets/fig-recall-by-chunk-size.gif)

*주황색은 1등 chunk만 볼 때(recall at 1)이고 파란색은 상위 3개를 볼 때(recall at 3)입니다. 80자로 자르면 1등 chunk만으로는 답의 절반을 놓칩니다.*

<details><summary>The math (optional)</summary>

chunk는 40자씩 겹칩니다. 80자로 자르면 문서 네 개가 chunk 30개가 됩니다. 200자로 자르면 9개가 되고 recall at 1과 recall at 3이 모두 1.00입니다.

낱말의 chunk 가중치는 등장 횟수에 `log(N / df) + 1`을 곱한 값입니다. N은 chunk의 수이고 df는 그 낱말이 든 chunk의 수입니다. 그다음 vector의 길이를 1로 맞추므로 두 vector의 내적이 곧 cosine 점수입니다.

</details>

## 만들기

겹치게 자르고 낱말에 가중치를 주고 cosine 점수로 chunk의 순위를 매깁니다.

```python
# chunk("abcdefghij", 5, 2) -> ["abcde", "defgh", "ghij"]
def chunk(text, size, overlap):
    step = size - overlap
    return [text[i:i + size] for i in range(0, max(len(text) - overlap, 1), step)]

# retrieve(ix, "Where is the serial number?")[0] -> (0.37, "warranty", 1, text of the chunk)
def retrieve(ix, question, k=3):
    scores = ix["mat"] @ embed(question, ix["index"], ix["idf"])  # one score per chunk
    return [(float(scores[j]), *ix["items"][j]) for j in np.argsort(-scores)[:k]]

# answer(ix, "Who won the football match yesterday?") -> "not found"
# whole_sentences drops the half sentence a cut leaves at either end
def answer(ix, question, k=3, min_score=0.15):
    score, src, i, text = retrieve(ix, question, k)[0]
    return "not found" if score < min_score else f"{whole_sentences(text, i)} [{src}#{i}]"
```

`recall_at(size, k)`는 답이 되는 글이 상위 k개 chunk에 들어가는 질문을 셉니다.

```bash
cd ai-engineering-in-motion
python3 -m pytest phases/18-real-world-ai-projects/02-a-knowledge-assistant -q
python3 phases/18-real-world-ai-projects/02-a-knowledge-assistant/code/main.py
```

## 실제 도구로 보기

실제 도우미는 학습된 embedding 모델과 vector database를 씁니다. 점검 방법은 같습니다. 직접 적어 둔 질문으로 recall at k를 봅니다.

Sources: [RAG paper](https://arxiv.org/abs/2005.11401),
[Sentence Transformers quickstart](https://www.sbert.net/docs/quickstart.html).

## 결과물

`outputs/skill-rag-assistant-check.md`는 RAG 도우미가 chunk 나누기와 citation과 not-found 규칙과 recall 점검을 갖췄는지 점검합니다.

## 연습 문제

1. `chunk("abcdefghij", 4, 2)`는 4글자를 자르고 매번 2글자씩 옮겨 갑니다. 조각을 모두 쓰세요.
2. 질문 여섯 개의 가장 좋은 점수는 0.58, 0.29, 0.48, 0.20, 0.37, 0.25입니다. `min_score`가 0.3이면 몇 번째 질문이 "not found"가 됩니까?
3. 가장 긴 문서가 362자입니다. 500자로 자르면 문서 네 개는 chunk 몇 개가 되고 답은 어떤 모습입니까?

<details><summary>정답</summary>

1. `abcd`, `cdef`, `efgh`, `ghij`입니다.
2. 두 번째, 네 번째, 여섯 번째입니다. 0.29와 0.20과 0.25가 0.3보다 낮습니다.
3. 문서마다 하나씩 chunk 4개입니다. 답이 늘 문서 전체라서 답은 들어 있지만 읽는 데 오래 걸립니다.

사이트 미션: recall at 1은 80자일 때와 같은 0.5에 머물고 recall at 3은 1.0으로 오릅니다.

</details>
