# 벡터 인덱스 처음부터 만들기 (A Vector Index From Scratch)

> 수백만 개의 점을 몇 군데만 들여다보고 검색하는 방법을 만들고 그 대가를 재어 봅니다.

**유형:** 만들기   **선수 지식:** 벡터와 행렬   **시간:** 약 15분

![벡터 인덱스 처음부터 만들기 (A Vector Index From Scratch) 표지 그림](../assets/cover.jpg)

*AI로 만든 그림 (Z-Image Turbo)*

## 쉽게 말하면

서가를 하나하나 걸어 다니며 책을 찾으면 느려요. 도서관은 책을 먼저 구역으로 나눠 두고 내 주제와 가장 가까운 구역으로만 걸어가게 해요.

구역 경계 바로 건너편에 꽂힌 책은 옆 구역도 열어 보지 않으면 놓쳐요. 더 많은 구역을 볼수록 맞는 책을 더 많이 찾지만 걷는 일도 늘어요.

## 핵심 용어

- **Vector**: 문장 같은 항목을 공간의 한 점으로 나타내는 숫자 목록입니다.
- **Nearest neighbour**: 저장된 점 중에서 질의 점과 가장 가까운 점입니다.
- **Index**: 검색이 대부분의 점을 건너뛸 수 있도록 미리 만들어 두는 추가 구조입니다.
- **Inverted list**: index 안에서 가까운 점들을 묶은 한 그룹이고 중심으로 이름을 붙입니다.
- **Recall**: 검색이 진짜 nearest neighbour 중에서 실제로 찾아낸 비율입니다.
- **Probe count**: 검색이 몇 개의 list를 열어 보는지입니다. 많이 열수록 더 많이 찾지만 일도 늘어납니다.

## 문제

상점에 상품 vector가 수백 개 있고 고객의 질의가 들어옵니다. 질의를 모든 vector와 비교하면 되지만 상품이 늘 때마다 느려집니다. 검색이 대부분의 vector를 건너뛰고도 맞는 것을 찾으려면 어떻게 해야 할까요?

## 개념

실제 AI 제품은 수백만 개의 vector를 검색하므로 recall이 조금 떨어지는 대신 일을 훨씬 줄입니다.

```text
점 600개를 list 12개로 나눔, 질의 60개의 평균
일 = 중심 12개 + 연 list에 든 점

연 list      거리 계산          recall
1개          12 +  44 =  56     0.88
2개          12 +  95 = 107     0.99
3개          12 + 148 = 160     1.00
12개 모두    12 + 600 = 612     1.00
전수 검색              600      1.00

list 3개: 160 / 600 = 일의 27%

recall 0.88: 진짜 이웃 5개 중
평균 4.4개쯤 찾음
```

[![질의가 list를 한 개 두 개 세 개 열어 가며 이웃을 찾는 영상](../assets/clip.gif)](../assets/clip.mp4)

*별은 질의입니다. 연 list(lists probed)가 밝아지고 주황색 점은 찾은 이웃이며 검은 고리는 진짜 이웃입니다.*

![점들이 가장 가까운 중심의 list로 묶이는 흐름](../assets/diagram-build.gif)

*점(파란색)에서 중심 12개(보라색)를 고르고 점마다 list 하나(초록색)에 넣습니다. 질의가 오기 전에 한 번만 합니다.*

![질의가 중심의 순위를 매기고 가까운 list만 훑는 흐름](../assets/diagram-search.gif)

*질의(파란색)가 중심의 순위를 매기고(보라색) 가장 가까운 list만 훑습니다(노란색).*

![열어 본 list 수에 따른 recall과 거리 계산 횟수](../assets/fig-recall-and-work.gif)

*왼쪽의 recall(파란색)은 list 세 개에서 1이 됩니다. 오른쪽의 거리 계산 횟수(distance checks, 주황색)는 list를 열 때마다 늘어납니다.*

<details><summary>The math (optional)</summary>

전수 검색은 질의마다 거리를 N번 계산합니다. list가 L개이고 p개를 열면 index는 약 `L + p × N / L`번 계산합니다. N = 600이고 L = 12일 때 하나를 열면 12 + 50 = 62번쯤입니다. 실제로 잰 56번이 더 적은 것은 연 list에 점이 평균 50개가 아니라 44개 들어 있었기 때문입니다.

</details>

## 만들기

전수 검색은 모든 점을 거리순으로 정렬합니다. index는 probe한 list 안의 점만 정렬합니다.

```python
# brute([(0, 0), (3, 0), (1, 1)], (0, 0), 2) -> [0, 2]
def brute(points, q, k):
    return sorted(range(len(points)), key=lambda i: d2(points[i], q))[:k]

# returns the ids found, the distance checks, and the lists opened
def search(index, points, q, k, nprobe):
    centres, lists = index
    probed = sorted(range(len(centres)), key=lambda j: d2(q, centres[j]))[:nprobe]
    cand = [i for j in probed for i in lists[j]]  # only these points are compared
    return sorted(cand, key=lambda i: d2(points[i], q))[:k], len(centres) + len(cand), probed
```

`build`는 k-means 몇 회로 중심을 고른 다음 각 점을 가장 가까운 중심 밑에 넣습니다.

```bash
cd ai-engineering-in-motion
python3 -m pytest phases/13-vector-databases-and-storage/01-a-vector-index-from-scratch -q
python3 phases/13-vector-databases-and-storage/01-a-vector-index-from-scratch/code/main.py
```

## 실제 도구로 보기

Chroma는 Python 프로세스 안에서 실행되거나 작은 서버로 실행됩니다. Qdrant는 Rust로 쓴 vector 검색 엔진입니다.
Milvus는 여러 종류의 index를 제공하고 여러 기계로 확장할 수 있습니다.

Sources: [Chroma docs](https://docs.trychroma.com/),
[Qdrant concepts](https://qdrant.tech/documentation/concepts/),
[Milvus documentation](https://milvus.io/docs).

## 결과물

`outputs/skill-tune-vector-search.md`는 전수 검색과 비교해 recall을 재고 목표에 닿을 때까지 probe 수를 올립니다.

## 연습 문제

1. 점 1,000개를 크기가 같은 list 20개에 나눠 담은 index가 있습니다. list 3개를 열면 거리를 몇 번 계산합니까?
2. 진짜 이웃은 점 4, 7, 9, 12, 30입니다. 검색이 4, 7, 12, 18, 21을 돌려주면 recall은 얼마입니까?
3. `code/main.py`에서 `600, 12, 5`를 `600, 1, 5`로 바꾸세요. 검색은 무엇이 됩니까?

<details><summary>정답</summary>

1. 중심 20개 + 점 3 x 50개 = 170번입니다. 전수 검색이면 1,000번입니다.
2. 4, 7, 12를 찾았으므로 3 / 5 = 0.6입니다.
3. 전수 검색이 됩니다. list 하나에 모든 점이 들어 있어서 recall은 1.00이고 일은 1 + 600 = 601번입니다.

사이트 미션: recall이 0.93으로 오릅니다. list 하나에 든 점이 두 배쯤으로 늘기 때문입니다. 대신 거리 계산이 56번에서 110번으로 늘어납니다.

</details>
