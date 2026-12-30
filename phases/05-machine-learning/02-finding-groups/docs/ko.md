# 군집 찾기 (Finding Groups)

> unsupervised learning은 정답이 없는 데이터에서 구조를 찾아내는 일입니다.

**유형:** 만들기   **선수 지식:** 직선을 맞추고 경계를 긋기   **시간:** 약 20분

![군집 찾기 (Finding Groups) 표지 그림](../assets/cover.jpg)

*AI로 만든 그림 (Z-Image Turbo)*

## 쉽게 말하면

이름표가 없는 사진 더미를 떠올려 보세요. 범주를 알려 주는 사람이 없어도 닮은 것끼리 무더기로 나눌 수 있어요. 이것이 unsupervised learning이에요. 답안지는 없고 데이터의 모양만 있어요.

자주 하는 일은 두 가지예요. 하나는 비슷한 것끼리 묶는 일이에요. 다른 하나는 많은 측정값을 핵심은 남긴 채 몇 개로 줄이는 일이에요.

## 핵심 용어

- **Clustering**: 이름표 없이 닮은 정도로 항목을 묶습니다.
- **k-means**: 중심 k개를 놓고 점을 배정한 뒤 중심을 옮기는 일을 반복합니다.
- **Inertia**: 점에서 자기 중심까지의 거리 제곱의 합입니다.
- **PCA**: 데이터가 가장 넓게 퍼진 방향을 찾습니다.
- **Explained variance**: 한 방향이 담은 퍼짐의 비율입니다.

## 문제

이름표 없는 2차원 점 90개가 있습니다. 군집이 몇 개이고 알고리즘이 찾을 수 있을까요? 또 숫자 3개짜리 행들이 거의 납작하게 놓여 있습니다. 숫자 2개로 대신할 수 있을까요?

## 개념

k-means는 단순한 두 동작을 변화가 없을 때까지 번갈아 합니다. 점이 가장 가까운 중심에 붙고 각 중심은 자기 점들의 한가운데로 옮겨 갑니다.

```text
한 줄 위의 점: 1, 2, 9, 10, 11
중심 두 개는 1과 2에서 시작

1회차: 묶음  1 | 2, 9, 10, 11
  새 중심  1과 (2 + 9 + 10 + 11) / 4 = 8
2회차: 2는 8보다 1에 더 가까움
  묶음  1, 2 | 9, 10, 11
  첫째 중심  (1 + 2) / 2 = 1.5
  둘째 중심  (9 + 10 + 11) / 3 = 10
3회차: 묶음이 그대로라서 멈춤

점마다 자기 중심까지 거리의 제곱
0.25 + 0.25 + 1 + 0 + 1 = 2.5
```

[![중심이 무작위 시작점에서 세 구름의 한가운데로 이동하는 영상](../assets/clip.gif)](../assets/clip.mp4)

*점은 가장 가까운 중심(별)의 색을 띱니다. 파란색과 주황색 중심이 한 구름 안에서 시작합니다. 거리 제곱의 합(total squared distance)이 1회차(round 1) 863에서 5회차 105로 줄어들고 그대로 머뭅니다.*

![k-means 반복](../assets/diagram-kmeans-loop.gif)

*중심이 더 움직이지 않으면 반복이 멈춥니다(Stop, 초록색).*

![PCA가 납작한 구름을 두 방향으로 줄이는 흐름](../assets/diagram-pca-flow.gif)

*PCA는 가장 긴 방향들을 찾아(보라색) 둘을 남기고(초록색) 얇은 방향을 버립니다.*

![팔꿈치 곡선과 PCA 비율](../assets/fig-elbow-and-pca.gif)

*왼쪽에서 거리 곡선은 군집 3개(주황 점)에서 꺾입니다. 오른쪽에서 두 방향이 퍼짐의 99.9%를 담습니다.*

<details><summary>The math (optional)</summary>

inertia는 점마다 배정된 중심까지 거리의 제곱을 모두 더한 값입니다. 한 번 돌 때마다 줄기만 합니다.

PCA는 데이터의 평균을 빼고 singular value decomposition을 합니다. singular value의 제곱을 총합으로 나눈 것이 분산의 비율입니다.

</details>

## 만들기

k-means 한 회차는 배정한 다음 이동하는 것입니다.

```python
# points 1, 2, 9, 10, 11 and centres 1, 2
lab = assign(X, c)  # groups 0, 1, 1, 1, 1
c = np.array([X[lab == j].mean(0) if np.any(lab == j) else c[j] for j in range(k)])  # 1, 8
```

PCA는 SVD 한 번이면 됩니다.

```python
# X: 90 rows of 3 numbers
_, s, vt = np.linalg.svd(X - X.mean(0), full_matrices=False)
ratio = s ** 2 / np.sum(s ** 2)  # 0.799, 0.200, 0.001
```

```bash
cd ai-engineering-in-motion
python3 -m pytest phases/05-machine-learning/02-finding-groups -q
python3 phases/05-machine-learning/02-finding-groups/code/main.py
```

## 실제 도구로 보기

실무에서는 scikit-learn의 `KMeans(n_clusters=3).fit(X)`와 `PCA(n_components=2).fit(X)`를 부릅니다. 그 중심을 `kmeans()`와 비교해 보세요.

Sources: [scikit-learn clustering](https://scikit-learn.org/stable/modules/clustering.html).

## 결과물

`outputs/skill-pick-k-and-check.md`는 군집을 믿기 전에 군집 수를 점검합니다.

## 연습 문제

1. 점이 2, 4, 10, 12에 있고 중심 두 개가 2와 4에서 시작합니다. 회차를 손으로 돌려 보세요. 중심은 어디에서 멈추고 거리 제곱의 합은 얼마입니까?
2. `code/main.py`는 군집 1개부터 6개까지 1140, 516, 105, 87, 71, 62를 출력합니다. 군집을 하나 늘릴 때마다 얼마씩 줄어듭니까?
3. `code/main.py`의 `make_plane`에서 `rng.normal(0, 0.1, (n, 3))`을 `rng.normal(0, 1.0, (n, 3))`으로 바꾸세요. 세 번째 비율은 어떻게 바뀌고 왜 그렇습니까?

<details><summary>정답</summary>

1. 3과 11에서 멈추고 합은 1 + 1 + 1 + 1 = 4입니다. 1회차 뒤에 중심이 2와 26 / 3 = 8.67이 되어 2회차에서 점 4가 묶음을 옮깁니다.
2. 624, 411, 18, 16, 9입니다. 3개 뒤로는 거의 줄지 않으므로 3개가 맞습니다.
3. 0.001에서 0.061로 커집니다. 잡음이 크면 얇은 판이 두꺼워져서 세 번째 방향이 더 중요해집니다.

사이트 미션: 2회차부터 변화가 멈춥니다. 1회차는 150.5이고 그 뒤로는 모두 105.4입니다.

</details>
