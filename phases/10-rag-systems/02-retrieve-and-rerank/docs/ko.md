# 검색하고 다시 줄 세우기 (Retrieve and Rerank)

> 뜻으로 찾고 정확한 낱말로도 찾아 목록을 합친 다음 꼼꼼한 읽기 단계가 가장 좋은 글을 고르게 합니다.

**유형:** 만들기   **선수 지식:** 청크 나누기와 임베딩   **시간:** 약 15분

![검색하고 다시 줄 세우기 (Retrieve and Rerank) 표지 그림](../assets/cover.jpg)

*AI로 만든 그림 (Z-Image Turbo)*

## 쉽게 말하면

도서관에서 책을 찾는 방법은 두 가지예요. 주제를 아는 사서는 같은 생각을 다룬 책을 건네 주지만 낯선 부품 번호는 알아보지 못해요. 카드 색인은 번호가 똑같은 책을 정확히 찾지만 다른 낱말로 쓴 책은 놓쳐요.

둘에게 모두 물어 답을 합치면 맞는 책이 위쪽에 남아요. 마지막으로 질문과 책을 나란히 놓고 읽는 사람이 가장 좋은 책을 골라요.

## 핵심 용어

- **Vector search**: 질문 vector와 가장 가까운 저장된 vector를 찾는 일입니다. 정확 검색은 전부 점수를 매기고 근사 index는 대부분을 건너뜁니다.
- **BM25**: 글에 들어 있는 드문 낱말에 점수를 더 주고 긴 글에는 보너스를 깎는 키워드 점수입니다.
- **Rank fusion**: 순위 목록을 합치는 방법입니다. 문서는 자기가 나온 목록마다 (60 더하기 순위)분의 1을 얻습니다.
- **Reranker**: 질문과 글 하나를 함께 읽고 그 짝에 점수를 매기는 두 번째 모델입니다. 상위 몇 개에만 씁니다.

## 문제

누가 에러 E1234가 무슨 뜻이냐고 묻습니다. 뜻 검색은 코드를 읽지 못해서 다른 에러의 페이지를 먼저 보여 줍니다. 키워드 검색은 맞는 페이지를 찾지만 동의어로 물어보면 놓칩니다.

## 개념

실제 질문에는 생각과 정확한 이름이 섞여 있으므로 둘을 모두 쓰고 마지막 후보는 꼼꼼히 확인해야 합니다.

```text
질문: what does E1234 mean
뜻 목록:       1등 문서 3   2등 문서 0
키워드 목록:   1등 문서 0   2등 문서 3

합치기: 두 목록에서 1 / (60 + 순위)를 더함
문서 3: 1/61 + 1/62 = 0.0164 + 0.0161 = 0.0325
문서 0: 1/62 + 1/61 = 0.0161 + 0.0164 = 0.0325
동점이라 먼저 만난 문서 3이 앞에 남음

reranker: 글에 들어 있는 질문 낱말의 비율
문서 0은 "E1234"와 "mean":  2개 중 2 = 1.0
문서 3은 "mean"만:          2개 중 1 = 0.5
문서 0이 맨 위로
```

[![글 일곱 개가 네 단계를 지나며 자리를 바꾸는 영상](../assets/clip.gif)](../assets/clip.mp4)

*초록색은 맞는 글인 문서 0이고 주황색은 코드가 다른 문서 3입니다. reranker가 초록색을 맨 위에 올립니다(reranked).*

![질문이 pipeline을 지나는 흐름](../assets/diagram-hybrid-pipeline.gif)

*뜻 검색(Meaning search, 파란색)과 키워드 검색(Keyword search, 보라색)의 결과를 합치고(노란색) 다시 정렬합니다(초록색).*

![두 검색이 서로의 빈틈을 메운다](../assets/diagram-search-gaps.gif)

*뜻 검색(파란색)은 코드를 놓치고 키워드 검색(보라색)은 코드를 잡습니다.*

![단계마다 문서 세 개의 순위](../assets/fig-rank-by-step.gif)

*문서 0(초록색)과 문서 3(주황색)은 reranker가 가를 때까지 자리를 바꿉니다. 세로축은 순위(rank)이고 1이 가장 좋습니다.*

<details><summary>The math (optional)</summary>

BM25는 질문의 낱말마다 `idf × tf × (k1 + 1) / (tf + k1 × (1 - b + b × length / average))`를 더합니다. k1은 1.5이고 b는 0.75입니다. `tf`는 글에 그 낱말이 나온 횟수이고 `idf`는 드문 낱말일수록 큽니다.

</details>

## 만들기

`dense_rank`는 저장된 vector 전부에 점수를 매겨 정렬합니다. `bm25_rank`는 낱말 개수로 같은 일을 합니다. `rrf`는 목록을 합치고 `rerank`는 상위 몇 개를 `coverage`로 다시 정렬합니다.

```python
# rrf([[3, 0], [0, 3], [0, 3]]) -> [0, 3]
def rrf(rankings, k=60):
    score = {}
    for r in rankings:
        for pos, i in enumerate(r, 1):  # 1st place gives 1/61
            score[i] = score.get(i, 0) + 1 / (k + pos)
    return sorted(score, key=lambda i: -score[i])

# coverage("what does E1234 mean", DOCS[3]) -> 0.5
def coverage(query, doc):
    q = set(words(query))
    return len(q & set(words(doc))) / len(q)
```

뜻 vector는 E1234 같은 코드를 일부러 무시합니다. 키워드 목록이 바로 그 약점을 메웁니다.

```bash
cd ai-engineering-in-motion
python3 -m pytest phases/10-rag-systems/02-retrieve-and-rerank -q
python3 phases/10-rag-systems/02-retrieve-and-rerank/code/main.py
```

## 실제 도구로 보기

실제 reranker는 Sentence Transformers의 cross-encoder 모델입니다. `coverage`를 대신하며 질문과 글을 하나의 입력으로 봅니다.

Sources: [cross-encoders](https://www.sbert.net/examples/applications/cross-encoder/README.html),
[rank fusion paper](https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf),
[Passage Re-ranking with BERT](https://arxiv.org/abs/1901.04085).

## 결과물

`outputs/skill-hybrid-search-check.md`는 retriever를 정확한 코드와 바꿔 쓴 질문으로 시험하고 합친 순서와 재정렬한 순서를 확인합니다.

## 연습 문제

1. 문서 A는 한 목록에서 1등, 다른 목록에서 4등입니다. 문서 B는 두 목록에서 모두 2등입니다. 합치면 어느 쪽이 이깁니까?
2. `code/main.py`에서 `rrf([d, s])`를 `rrf([d, s, s])`로 바꾸세요. 합친 목록의 1등은 어느 문서입니까?
3. 긴 설명서의 1쪽에 "E1234"가 있고 9쪽에는 다른 이야기를 하는 "mean"이 있습니다. `coverage`는 몇 점을 줍니까?

<details><summary>정답</summary>

1. B입니다. B는 1/62 + 1/62 = 0.0323이고 A는 1/61 + 1/64 = 0.0320입니다. 괜찮은 자리 둘이 1등 한 번보다 낫습니다.
2. 문서 0입니다. 이제 세 목록 중 두 곳에서 1등입니다.
3. 두 낱말이 모두 있으므로 만점인 1.0을 줍니다. 낱말만 세기 때문입니다. 실제 reranker는 두 낱말이 서로 관련 있는지까지 읽습니다.

사이트 미션: 네 목록이 모두 0, 1, 2, 6으로 시작합니다. 질문에 코드가 없어서 두 검색이 같은 낱말 두 개를 보고 같은 순서를 냅니다.

</details>
