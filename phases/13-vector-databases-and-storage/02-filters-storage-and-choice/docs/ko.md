# 필터와 저장과 선택 (Filters, Storage and Choice)

> 규칙이 붙은 검색을 정직하게 지키고 vector를 감당할 수 있는 비용으로 저장하는 방법을 만들어 봅니다.

**유형:** 만들기   **선수 지식:** 벡터 인덱스 처음부터 만들기   **시간:** 약 15분

![필터와 저장과 선택 (Filters, Storage and Choice) 표지 그림](../assets/cover.jpg)

*AI로 만든 그림 (Z-Image Turbo)*

## 쉽게 말하면

가게 직원에게 내 취향에 가장 가까운 셔츠 다섯 벌을 달라고 하되 사이즈는 하나만 정했다고 해 보세요. 직원이 가장 가까운 다섯 벌을 먼저 집고 사이즈가 틀린 것을 빼면 한 벌만 남거나 하나도 안 남을 수 있어요.

직원이 맞는 사이즈를 먼저 따로 모은 다음 그중에서 가장 가까운 다섯 벌을 고르면 맞는 옷이 다섯 벌 이상 있는 한 다섯 벌을 받아요. 순서가 결과가 모자라는지를 정해요.

## 핵심 용어

- **Metadata filter**: 사이즈나 날짜처럼 항목의 라벨에 거는 규칙으로 모든 결과가 통과해야 합니다.
- **Selectivity**: filter를 통과하는 항목의 비율입니다. 비율이 작으면 엄격한 filter입니다.
- **Post-filter**: 먼저 검색하고 규칙을 통과하지 못한 결과를 나중에 버립니다.
- **Pre-filter**: 먼저 규칙을 적용하고 통과한 항목 안에서만 검색합니다.
- **Quantization**: 각 숫자를 더 적은 비트로 저장해 메모리를 아끼는 방법이고 작은 반올림 오차가 생깁니다.

## 문제

상점 검색은 재고가 있는 상품만 가장 가까운 다섯 개로 돌려줘야 합니다. 그런데 화면에 두 개만 나오거나 하나도 안 나올 때가 있습니다. 같은 검색이 어떤 filter에서는 잘 되고 어떤 filter에서는 실패하는 이유는 무엇일까요?

## 개념

실제 AI 제품은 고객이나 날짜나 언어 같은 filter를 걸고 검색하므로 filter와 검색의 순서에 따라 결과가 모자랄 수 있습니다.

```text
재고가 있는 상품 중 가장 가까운 5개 찾기
상품 600개, 4개 중 1개만 재고 있음

먼저 검색하고 나중에 거르기
가까운 5개가 각각 0.25 확률로 재고 있음
5 x 0.25 = 평균 1.25개 남음
(질의 60개로 잰 값은 1.32)

먼저 거르고 나중에 검색하기
600 x 0.25 = 재고 있는 상품 150개
그 150개 중 가까운 5개 = 결과 5개

숫자 768개짜리 vector 1,000,000개의 메모리
float32, 4바이트씩: 3,072,000,000바이트
int8, 1바이트씩:      768,000,000바이트
```

[![filter가 점의 100%에서 2%로 조여지며 사후 filter의 결과가 사라지는 영상](../assets/clip.gif)](../assets/clip.mp4)

*별은 질의이고 검은 점은 filter를 통과한 점입니다. 주황색 고리는 전체에서 가장 가까운 다섯 개이고 파란 사각형은 통과한 점 중 가장 가까운 다섯 개입니다.*

![filter와 검색의 두 가지 순서](../assets/diagram-order.gif)

*같은 두 단계를 순서만 바꾸면 1.3개쯤 남거나(빨간색) 5개가 다 나옵니다(초록색).*

![PostgreSQL과 관리형 서비스와 전용 엔진 중 고르는 갈림길](../assets/diagram-choice.gif)

*내 데이터가 이미 있는 곳에서 출발합니다. PostgreSQL(초록색), 관리형 서비스(managed service, 파란색), hybrid 검색 엔진(보라색) 중에서 고릅니다.*

![filter 비율에 따른 결과 수와 float32 대 int8 메모리](../assets/fig-filters-and-memory.gif)

*왼쪽에서 검색 뒤 filter(filter after search, 주황색)는 결과가 바닥나고 검색 앞 filter(파란색)는 5개를 지킵니다. 오른쪽은 float32(주황색)와 int8(파란색)의 메모리입니다.*

<details><summary>The math (optional)</summary>

filter가 점의 `s` 비율을 무작위로 남기면 post-filter는 가장 가까운 k개 중 약 `k × s`개를 돌려줍니다. pre-filter는 통과한 점이 k개 이상이면 언제나 k개를 돌려줍니다.

메모리는 `n × dim × 숫자당 바이트`입니다.

int8은 가장 큰 숫자를 127에 맞추므로 반올림 오차는 한 칸의 절반 이하입니다.
레슨의 16개 숫자짜리 vector에서 recall은 1.00에서 0.975로 조금 내려갑니다.

</details>

## 만들기

두 filter는 같은 nearest 검색을 씁니다. 순서만 다릅니다.

```python
# with s = 0.25: about 1.3 of 5 results left
def post_filter(points, tags, q, k, s):
    return [i for i in nearest(points, q, k) if tags[i] < s]

# with s = 0.25: always 5 results here
def pre_filter(points, tags, q, k, s):
    return nearest(points, q, k, [i for i in range(len(points)) if tags[i] < s])
```

`to_int8`은 가장 큰 숫자를 127에 맞추고 모든 숫자를 정수 한 칸으로 반올림합니다.

```python
# to_int8([[1.27, -0.5], [0.3, 0.0]]) -> [[127, -50], [30, 0]], step 0.01
def to_int8(vecs):
    scale = max(abs(x) for v in vecs for x in v) / 127
    return [[round(x / scale) for x in v] for v in vecs], scale
```

```bash
cd ai-engineering-in-motion
python3 -m pytest phases/13-vector-databases-and-storage/02-filters-storage-and-choice -q
python3 phases/13-vector-databases-and-storage/02-filters-storage-and-choice/code/main.py
```

## 실제 도구로 보기

Qdrant는 payload filter를 검색이 끝난 뒤가 아니라 검색하는 동안 적용합니다. Pinecone은 vector마다 metadata를 저장하는 관리형 vector database입니다.
Weaviate는 keyword 점수와 vector 점수를 섞는 hybrid search를 더합니다. pgvector는 PostgreSQL에 vector 열을 더해서 일반 SQL filter를 그대로 씁니다.

Sources: [Qdrant concepts](https://qdrant.tech/documentation/concepts/),
[Pinecone overview](https://docs.pinecone.io/guides/get-started/overview),
[Weaviate documentation](https://docs.weaviate.io/weaviate),
[pgvector README](https://github.com/pgvector/pgvector).

## 결과물

`outputs/skill-choose-a-vector-store.md`는 filter 순서와 메모리 크기와 vector를 둘 곳을 점검합니다.

## 연습 문제

1. filter가 점의 40%를 남깁니다. 가장 가까운 10개 중 약 몇 개가 통과합니까?
2. `code/main.py`에서 `0.1, 0.02)`를 `0.1, 0.005)`로 바꾸세요. 점 600개 중 3개만 통과합니다. 5개를 달라고 하면 `pre_filter`는 몇 개를 돌려줍니까?
3. 숫자 384개짜리 vector 10,000,000개는 float32와 int8로 메모리를 각각 얼마나 차지합니까?

<details><summary>정답</summary>

1. 10 x 0.4 = 4개입니다. 10개를 기대하려면 10 / 0.4 = 25개를 가져옵니다.
2. 3개입니다. 비율이 반올림되어 0%로 찍힌 줄에 나옵니다. 통과한 점이 5개 이상일 때만 5개를 약속합니다.
3. 10,000,000 x 384 x 4 = 15,360,000,000바이트로 약 15.4GB입니다. int8은 4분의 1인 약 3.8GB입니다.

사이트 미션: 20 x 0.25 = 5이므로 평균 5개쯤(4.93)입니다. 하지만 평균일 뿐이고 질의마다 2개에서 10개까지 다릅니다.

</details>
