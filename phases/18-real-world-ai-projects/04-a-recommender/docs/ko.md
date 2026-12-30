# 추천기 (A Recommender)

> 좋아요 행렬로 추천기 세 개를 만들고 사용자마다 좋아요 하나를 숨겨서 인기 순위 기준선을 넘는 것만 남깁니다.

**유형:** 만들기   **선수 지식:** 18/02 지식 도우미   **시간:** 약 15분

![추천기 (A Recommender) 표지 그림](../assets/cover.jpg)

*AI로 만든 그림 (Z-Image Turbo)*

## 쉽게 말하면

추천기는 다음에 무엇을 좋아할지 맞히는 도구예요. 점원이 내가 고른 것을 보고 비슷한 손님이 고른 것을 가리켜 주는 모습을 떠올려 보세요.

점원이 잘하는지 보려면 내가 좋아한 것 하나를 몰래 숨기고 목록에 나오는지 봐요. 게으른 경쟁자는 "가장 인기 있는 상품"이라고 적힌 팻말이에요. 점원이 팻말을 못 이기면 점원을 돌려보내요.

## 핵심 용어

- **Popularity baseline**: 모든 사용자에게 전체에서 좋아요를 가장 많이 받은 항목을 보여 주는 추천기입니다.
- **Hold-out**: 추천기를 시험하려고 일부러 데이터에서 숨긴 좋아요 항목입니다.
- **Hit rate at k**: 숨긴 항목이 추천 상위 k개 안에 나오는 사용자의 비율입니다.
- **Item-item similarity**: 같은 사용자가 두 항목을 모두 좋아해서 둘이 비슷하다고 매기는 점수입니다.
- **Matrix factorization**: 사용자와 항목을 학습한 숫자 몇 개로 나타낸 뒤 서로 곱해서 모든 짝의 점수를 내는 방법입니다. SVD가 그중 하나입니다.

## 문제

누가 무엇을 좋아했는지 담은 행렬이 있습니다. 어느 방법을 실제로 써야 하고 가장 인기 있는 항목을 보여 주는 것보다 낫다는 것을 어떻게 알 수 있을까요?

## 개념

모든 방법을 같은 숨긴 항목으로 비교하고 사용자가 이미 좋아한 것은 절대 추천하지 않습니다.

```text
좋아요: 차 4개, 머그컵 4개, 모자 9개
차와 머그컵을 둘 다 좋아한 사람 3명
차와 모자를 둘 다 좋아한 사람   2명

비슷함 = 둘 다 / sqrt(좋아요 x 좋아요)
차와 머그컵  3 / sqrt(4 x 4) = 0.75
차와 모자    2 / sqrt(4 x 9) = 0.33

차만 좋아한 사람에게 추천하는 것
인기 순위    모자 (좋아요 9개)
item-item    머그컵 (0.75)

숨긴 항목 289개 중 상위 10개에 든 것
인기 순위  126 / 289 = 0.44
item-item  174 / 289 = 0.60
plain SVD  119 / 289 = 0.41
```

[![사용자 한 명의 좋아요와 숨긴 항목과 방법별 상위 열 개를 보여 주는 영상](../assets/clip.gif)](../assets/clip.mp4)

*파란색 칸은 좋아한(liked) 항목이고 점선 상자는 숨긴(hidden) 항목이고 주황색 표시는 방법마다 고른 상위 열 개입니다. 이 사용자는 item-item만 숨긴 항목을 맞힙니다.*

![사용자마다 좋아요 하나를 숨기고 점수를 매겨 적중을 세는 흐름](../assets/diagram-holdout-flow.gif)

*좋아요 하나를 숨기고(보라색) 점수를 매겨 목록을 만든 다음(파란색) 숨긴 항목이 들어 있으면 적중(Hit)으로 셉니다(초록색).*

![item-item은 인기 기준선을 넘고 plain SVD는 넘지 못하는 관문](../assets/diagram-popularity-gate.gif)

*인기 순위(Popularity, 회색)의 점수가 합격선입니다. item-item(초록색)은 넘고 plain SVD(빨간색)는 넘지 못합니다(below the bar).*

![목록 길이 세 가지에서 방법 셋의 적중률](../assets/fig-hit-rate-by-method.gif)

*회색은 인기 순위(popularity)이고 파란색은 item-item이고 주황색은 plain SVD입니다. 상위 5개(top 5)에서는 item-item이 비길 뿐입니다.*

<details><summary>The math (optional)</summary>

좋아요는 합성 데이터입니다. 사용자 300명과 항목 60개와 취향 묶음 네 개가 있고 전체 사용자의 36~40%가 좋아하는 항목이 여섯 개 있습니다. 좋아요가 3개 이상인 사용자는 289명이므로 숨긴 항목도 289개입니다.

인기 순위, item-item, plain SVD의 적중은 상위 5개에서 102, 104, 81이고 상위 20개에서 166, 236, 179입니다.

사용자가 289명이면 0.44 근처 비율의 오차는 약 0.03입니다. 상위 10개의 차이는 48 / 289 = 0.17로 그보다 훨씬 크고 상위 5개의 2건 차이는 잡음입니다.

</details>

## 만들기

모든 사용자에 대해 모든 항목의 점수를 매기고 이미 좋아한 항목을 가린 다음 상위 열 개를 고릅니다.

```python
# likes tea 4, mug 4, hat 9 as in the box above:
# a user who likes only tea scores tea 0, mug 0.75, hat 0.33
def item_item(train):
    norm = np.linalg.norm(train, axis=0) + 1e-9
    sim = (train.T @ train) / np.outer(norm, norm)
    np.fill_diagonal(sim, 0)
    return train @ sim

# scores [0.2, 0.9, 0.5], item 1 already liked, k=2 -> [2, 0]
def top_k(scores, train, k=K):         # K = 10
    s = scores.copy()
    cold = np.abs(s).sum(axis=1) == 0  # users with no likes
    s[cold] = popularity(train)[cold]
    s[train > 0] = -np.inf             # never recommend a liked item
    return np.argsort(-s, axis=1)[:, :k]
```

좋아요가 하나도 없는 사용자는 점수가 모두 0이므로 `top_k`가 그 사용자에게 인기 순위 목록을 줍니다.

```bash
cd ai-engineering-in-motion
python3 -m pytest phases/18-real-world-ai-projects/04-a-recommender -q
python3 phases/18-real-world-ai-projects/04-a-recommender/code/main.py
```

## 실제 도구로 보기

MovieLens 같은 실제 데이터와 `implicit` 같은 라이브러리 모델도 같은 점검을 거칩니다. hit rate를 인기 순위와 비교합니다.

Sources: [GroupLens MovieLens datasets](https://grouplens.org/datasets/movielens/),
[implicit docs](https://benfred.github.io/implicit/),
[Neural Collaborative Filtering](https://arxiv.org/abs/1708.05031).

## 결과물

`outputs/skill-recommender-baseline-check.md`는 추천기가 hold-out과 인기 순위 기준선과 본 항목 제외를 갖췄는지 점검합니다.

## 연습 문제

1. 사용자 네 명의 숨긴 항목은 B, D, A, C입니다. 상위 2개 목록은 차례로 A B, A C, A B, D C입니다. hit rate at 2와 hit rate at 1은 얼마입니까?
2. 좋아요가 차 5개, 머그컵 8개, 모자 3개입니다. 새 사용자는 좋아요가 없습니다. k = 2일 때 `top_k`는 무엇을 돌려줍니까?
3. `main.py`에서 `compare().items()`를 `compare(1).items()`로 바꿔 다른 무작위 데이터를 만듭니다. item-item이 여전히 앞섭니까?

<details><summary>정답</summary>

1. 2에서는 1번, 3번, 4번 사용자가 적중이므로 3 / 4 = 0.75입니다. 1에서는 3번 사용자뿐이므로 1 / 4 = 0.25입니다.
2. 가장 인기 있는 둘인 머그컵과 차를 차례로 돌려줍니다.
3. 앞섭니다. 인기 순위 0.45, item-item 0.61, SVD 0.40이 나옵니다.

사이트 미션: 둘 다 넘지 못합니다. rank 2는 0.43이고 rank 8은 0.38인데 인기 순위는 0.44 그대로입니다.

</details>
