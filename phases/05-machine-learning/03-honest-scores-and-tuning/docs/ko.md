# 정직한 점수와 튜닝 (Honest Scores and Tuning)

> 모델이 본 적 없는 행으로 점수를 매기고 마지막 시험을 엿보지 않고 설정을 고릅니다.

**유형:** 만들기   **선수 지식:** 직선을 맞추고 경계를 긋기   **시간:** 약 20분

![정직한 점수와 튜닝 (Honest Scores and Tuning) 표지 그림](../assets/cover.jpg)

*AI로 만든 그림 (Z-Image Turbo)*

## 쉽게 말하면

시험 문제를 미리 본 학생은 아무것도 배우지 않고도 만점을 받을 수 있어요. 모델도 같아요. 훈련에 쓴 행에서 받은 점수는 별로 알려 주는 것이 없어요.

그러니 일부 행을 잠가 두세요. 나머지로 튜닝하고 잠가 둔 행은 마지막에 한 번만 열어서 보고할 점수를 얻어요.

## 핵심 용어

- **Overfitting**: 훈련 행에 너무 꼭 맞춰서 새 행에서는 더 못하는 것입니다.
- **Validation set**: 설정을 비교하는 데 쓰고 모델을 맞추는 데는 쓰지 않는 행입니다.
- **Cross-validation**: 떼어 놓는 조각을 돌려 가며 점수를 평균냅니다.
- **Hyperparameter**: 다항식 차수처럼 맞추기 전에 고르는 설정입니다.
- **Test set**: 마지막 점수 한 번을 위해 봉인해 둔 행입니다.

## 문제

잡음이 낀 점 60개가 있습니다. 차수가 높은 다항식은 언제나 훈련 점에 더 잘 맞습니다. 어느 차수를 믿어야 하고 어떤 점수를 정직하게 보고할 수 있을까요?

## 개념

먼저 나눕니다. 개발용 행 30개와 봉인한 시험용 행 30개입니다. 개발용 행 안에서는 5-fold cross-validation이 맞춤에 쓰이지 않은 조각으로 차수마다 점수를 매깁니다.

```text
개발용 30행을 5조각으로 나눔
매번 떼어 두는 행: 30 / 5 = 6
맞추는 데 쓰는 행: 30 - 6 = 24

차수 4가 조각마다 낸 평균제곱오차
0.149  0.224  0.213  0.081  0.088
모두 더하면 0.755
교차 검증 오차: 0.755 / 5 = 0.151

차수 1: 0.232
차수 4: 0.151  <- 가장 낮으므로 고름
차수 9: 120.314
```

[![차수가 오르면 곡선이 점에 붙고 검증 오차는 올라가는 영상](../assets/clip.gif)](../assets/clip.mp4)

*차수(degree) 1에서 9까지 훈련 오차(training, 파란색)는 0.08 근처에서 평평해집니다. 검증 오차(validation, 주황색)는 차수 4에서 바닥을 찍고 120까지 치솟습니다.*

![개발용 행과 봉인한 시험용 행](../assets/diagram-split-plan.gif)

*파란 칸의 행으로 맞추고 고릅니다. 빨간 칸의 시험용 행(test rows)은 한 번만 엽니다.*

![차수를 시도하고 떼어 둔 조각으로 점수를 매겨 가장 좋은 것을 남기는 순서](../assets/diagram-tuning-loop.gif)

*모든 차수가 같은 5-fold 시험을 받습니다. 평균 오차가 가장 낮은 차수를 남깁니다(초록색).*

![차수별 훈련 오차와 검증 오차 그리고 엿보기 효과](../assets/fig-validation-and-peeking.gif)

*왼쪽에서 파란색은 훈련 오차이고 주황색은 교차 검증 오차입니다. 오른쪽에서 무작위 추측기 300개 중 최고는 고르는 데 쓴 행(주황색)에서 0.80이지만 새 행(fresh rows, 파란색)에서는 0.50입니다.*

<details><summary>The math (optional)</summary>

5-fold에서는 모든 행이 정확히 한 번씩 떼어집니다. 교차 검증 오차는 떼어 둔 조각 5개의 평균제곱오차를 평균낸 값입니다.

동전 던지기 추측기 300개가 라벨 20개를 맞히면 가장 좋은 것은 운만으로 0.5를 훨씬 넘습니다. 한 집합에서 승자를 뽑고 같은 집합에서 보고하면 점수가 부풀려집니다.

</details>

## 만들기

cross-validation은 떼어 둔 조각을 도는 반복문입니다.

```python
# 30 rows, k = 5, degree d = 4
for val in folds(len(x), k):                   # 6 row numbers held out
    tr = np.setdiff1d(np.arange(len(x)), val)  # the other 24
    errs.append(mse(fit(x[tr], y[tr], d), x[val], y[val]))
# errs: 0.149, 0.224, 0.213, 0.081, 0.088
```

개발용 행에서 차수를 고르고 봉인한 행은 한 번만 채점합니다.

```python
d = pick(xd, yd)  # 4
print(mse(fit(xd, yd, d), xt, yt))  # 0.062 on the sealed rows
```

```bash
cd ai-engineering-in-motion
python3 -m pytest phases/05-machine-learning/03-honest-scores-and-tuning -q
python3 phases/05-machine-learning/03-honest-scores-and-tuning/code/main.py
```

## 실제 도구로 보기

실무에서는 scikit-learn의 `cross_val_score`와 `GridSearchCV`를 부릅니다. 같은 행에서 그 최적 차수가 `pick()`과 같은지 확인해 보세요.

Sources: [scikit-learn cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html).

## 결과물

`outputs/skill-honest-evaluation.md`는 평가에 누수와 엿보기가 있는지 점검합니다.

## 연습 문제

1. 30행을 3조각으로 나누면 매번 몇 행을 떼어 두고 몇 행으로 맞춥니까? 10조각이면 어떻습니까?
2. 설정 A의 조각별 오차는 0.2, 0.1, 0.3이고 설정 B는 0.1, 0.1, 0.7입니다. 어느 쪽을 고릅니까?
3. `code/main.py`에서 `n_models: int = 300`을 `n_models: int = 3000`으로 바꾸세요. 출력 마지막 줄의 두 점수는 어떻게 바뀝니까?

<details><summary>정답</summary>

1. 3조각이면 10행을 떼어 두고 20행으로 맞춥니다. 10조각이면 3행을 떼어 두고 27행으로 맞춥니다.
2. A입니다. A의 평균은 0.6 / 3 = 0.2이고 B의 평균은 0.9 / 3 = 0.3입니다.
3. 고르는 데 쓴 행의 점수는 0.80에서 0.85로 오르고 새 행은 0.50 근처 그대로입니다. 추측기가 많으면 고를 운이 많아질 뿐 실력은 늘지 않습니다.

사이트 미션: 여기서는 `k=5`가 더 큽니다. `k=5`는 0.151이고 `k=3`은 0.124입니다.

</details>
