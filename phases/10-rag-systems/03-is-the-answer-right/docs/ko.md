# 답이 맞는지 채점하기 (Is the Answer Right?)

> 검색 단계와 답변 단계를 따로 채점해서 틀린 답이 고쳐야 할 단계를 가리키게 합니다.

**유형:** 만들기   **선수 지식:** 검색하고 다시 줄 세우기   **시간:** 약 15분

![답이 맞는지 채점하기 (Is the Answer Right?) 표지 그림](../assets/cover.jpg)

*AI로 만든 그림 (Z-Image Turbo)*

## 쉽게 말하면

RAG 시스템은 두 곳에서 틀릴 수 있어요. 노트를 펼쳐 놓고 시험을 보는 학생을 떠올려 보세요. 정답이 적힌 쪽을 아예 펼치지 않으면 답이 틀리고 그 쪽을 펼쳤는데도 지어낸 줄을 덧붙이면 답은 여전히 나빠요.

전체 점수 하나로는 어느 쪽인지 알 수 없어서 단계마다 따로 점수를 매겨요.

## 핵심 용어

- **Gold passage**: 시험 질문의 답이 들어 있다고 사람이 표시해 둔 글입니다.
- **Recall@k**: 시험 질문 가운데 gold passage가 상위 k개 안에 든 비율입니다.
- **MRR**: 순위 역수의 평균입니다. 질문마다 gold passage 순위로 1을 나눈 값을 구해 평균을 냅니다.
- **Faithfulness**: 답변의 문장 가운데 찾아 온 글이 뒷받침하는 문장의 비율입니다. 사실인지가 아니라 근거가 있는지를 봅니다.

## 문제

도움말 봇이 짧은 정책 글 아홉 개를 보고 답합니다. 시험 질문 다섯 개를 던지면 세 개는 맞고 두 개는 틀립니다. 맞는 글을 못 찾은 것일까요 아니면 찾았는데 무시한 것일까요?

## 개념

검색과 답변을 따로 채점하면 어느 단계를 고쳐야 하는지 알 수 있습니다.

```text
시험 질문                       맞는 글의 순위
return window (반품 기간)       2
refund time (환불 시간)         1
software (소프트웨어)           1
broken item (부서진 물건)       8
gift cards (선물 카드)          1

recall@1: 1등이 5개 중 3개       = 0.6
recall@3: 1~3등이 5개 중 4개     = 0.8
MRR: (1/2 + 1 + 1 + 1/8 + 1) / 5
   = 3.625 / 5 = 0.725 (main.py는 0.72로 출력)

문장이 2개인 답의 충실도,
하나는 글에서 베끼고 하나는 지어냄:
2개 중 1개만 뒷받침됨 = 0.5
```

[![질문 다섯 개를 하나씩 채점하는 영상](../assets/clip.gif)](../assets/clip.mp4)

*맞는 글은 초록색입니다. 아래에서 초록 막대는 recall@1(found at rank 1), 파란 막대는 recall@3(found in top 3)과 MRR이고 주황 막대는 지어낸 문장이 있을 때의 충실도입니다.*

![단계마다 따로 매기는 점수](../assets/diagram-score-steps.gif)

*검색(Retrieve, 파란색)과 답변(Answer, 초록색)은 점수가 따로 있습니다.*

![어느 단계가 틀렸나](../assets/diagram-triage.gif)

*맞는 글을 못 찾음(빨간색), 찾고도 무시함(노란색), 글에 없는 말을 함(보라색)으로 나뉘고 고치는 곳도 다릅니다.*

![gold passage 순위와 충실도](../assets/fig-retrieval-and-faithfulness.gif)

*주황색이 문제입니다. 부서진 물건(broken item)의 맞는 글은 8등이고 지어낸 문장 하나(adds one invented line)가 충실도를 절반으로 깎습니다.*

<details><summary>The math (optional)</summary>

받은 물건이 부서졌을 때를 묻는 질문은 어느 글과도 겹치는 낱말이 없어서 모든 글의 점수가 0이고 순서는 임의입니다.

문장의 내용어 가운데 0.6 이상이 상위 세 글에 나오면 그 문장은 뒷받침된 것입니다. 맨 위 글을 그대로 베끼면 1.0점입니다. 지어낸 문장은 "Shipping is always free."(배송은 언제나 무료)입니다.

</details>

## 만들기

`rank`는 겹치는 드문 낱말로 글의 순서를 정합니다. `recall_at_k`와 `mrr`은 gold passage 순위를 숫자 두 개로 바꿉니다.

```python
# recall_at_k([2, 1, 1, 8, 1], 3) -> 0.8
def recall_at_k(ranks, k):
    return sum(r <= k for r in ranks) / len(ranks)

# mrr([2, 1, 1, 8, 1]) -> 0.725
def mrr(ranks):
    return sum(1 / r for r in ranks) / len(ranks)

# 1 of the 3 words is in the context, 1/3 < 0.6 -> False
def supported(sentence, context, need=0.6):
    w = words(sentence)  # shipping, always, free
    return len(w & words(context)) / len(w) >= need
```

`faithfulness`는 답변을 문장으로 나눠 뒷받침되는 문장을 셉니다. 충실한 답도 틀릴 수 있습니다. 첫 번째 질문은 맨 위 글이 엉뚱한 글이고 그 글을 베끼면 그 글에는 충실합니다.

```bash
cd ai-engineering-in-motion
python3 -m pytest phases/10-rag-systems/03-is-the-answer-right -q
python3 phases/10-rag-systems/03-is-the-answer-right/code/main.py
```

## 실제 도구로 보기

Ragas는 언어 모델을 심판으로 써서 이 단계들을 채점하므로 사람이 만든 정답이 필요 없습니다. 같은 질문 다섯 개로 돌려 보고 충실도를 우리 점수와 비교해 보세요.

Sources: [RAGAS paper](https://arxiv.org/abs/2309.15217),
[Ragas documentation](https://docs.ragas.io/).

## 결과물

`outputs/skill-rag-scorecard.md`는 작은 시험 세트를 만들고 단계마다 recall, MRR, 충실도를 보고합니다.

## 연습 문제

1. 질문 네 개의 맞는 글이 1등, 2등, 4등, 1등입니다. recall@1, recall@3, MRR을 구하세요.
2. `code/main.py`에서 `shows up broken`을 `shows up damaged`로 바꾸세요. 파손 물품(Damaged items)을 다루는 글은 이제 몇 등이고 recall@3은 얼마입니까?
3. 문장이 4개인 답이 있습니다. 하나는 지어냈고 하나는 찾아 온 글 중 엉뚱한 글에서 베꼈습니다. 충실도는 얼마입니까?

<details><summary>정답</summary>

1. recall@1은 2 / 4 = 0.5, recall@3은 3 / 4 = 0.75, MRR은 (1 + 1/2 + 1/4 + 1) / 4 = 0.6875입니다.
2. 이제 질문과 글이 "damaged"를 함께 가지므로 1등입니다. recall@3은 5 / 5 = 1.0이 됩니다.
3. 3 / 4 = 0.75입니다. 엉뚱한 글에서 베낀 문장도 뒷받침된 것으로 셉니다. 그래서 충실도가 높아도 답이 맞다는 뜻은 아닙니다.

사이트 미션: 5등이고 recall@3은 0.6으로 내려갑니다. 겹치는 낱말이 없어서 모든 글이 0점이고 목록에 놓인 순서가 그대로 순위가 됩니다. 그 글이 마침 다섯 번째입니다.

</details>
