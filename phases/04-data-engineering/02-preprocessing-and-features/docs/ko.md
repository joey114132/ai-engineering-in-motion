# 전처리와 특성 (Preprocessing and Features)

> 정리된 표를 시험 행을 엿보지 않고 모델이 쓸 수 있는 숫자로 바꿉니다.

**유형:** 만들기   **선수 지식:** 수집과 정리   **시간:** 약 15분

![전처리와 특성 (Preprocessing and Features) 표지 그림](../assets/cover.jpg)

*AI로 만든 그림 (Z-Image Turbo)*

## 쉽게 말하면

preprocessing은 빈칸을 채우고 열들을 같은 눈금으로 맞추는 일이에요. 각 단계는 데이터에서 숫자 하나를 배워요. 빈칸을 채울 가운데 값이 그런 숫자예요.

그 숫자는 연습 문제 행에서만 배우세요. 시험 행까지 섞으면 평균이 시험 쪽으로 움직여서 시험이 연습과 더 닮아 보여요. 그러면 실제로 쓸 때보다 점수가 좋아 보여요.

## 핵심 용어

- **Imputation**: 빈칸을 학습 행의 median 같은 배운 값으로 채우는 일입니다.
- **Standardisation**: 열을 평균 0 퍼짐 1로 옮겨서 모든 열이 같은 눈금을 쓰게 합니다.
- **One-hot encoding**: 범주 하나를 범주마다 예 아니오 열 하나로 바꿉니다.
- **Feature engineering**: 나이 45 이상인지 알려 주는 표시처럼 기존 열로 새 열을 만듭니다.
- **Data leakage**: 시험 행의 정보가 학습에 새어 들어가서 점수가 실제보다 좋아 보이는 일입니다.

## 문제

표에는 열두 명이 있고 나이가 빈 사람이 둘이며 도시는 글자입니다. 모델에는 숫자가 필요합니다. 나누기 전에 스케일하면 시험 행의 나이가 스케일에 몰래 영향을 줍니다. 이 누수 없이 표를 어떻게 준비할까요?

## 개념

먼저 나누고 train 행에서 숫자를 배운 다음 그 숫자를 모든 행에 똑같이 적용합니다.

```text
train 9행: 중앙값 45, 평균 45, 퍼짐 6.73
test 나이 3개: 36, 29, 31

정직한 계산(train 평균을 빼고 퍼짐으로 나눔)
(36 - 45) / 6.73 = -1.34
(29 - 45) / 6.73 = -2.38
(31 - 45) / 6.73 = -2.08
평균: (-1.34 - 2.38 - 2.08) / 3 = -1.93

누수된 계산(12행 전부): 평균 40.83, 퍼짐 8.13
test 나이 평균: (36 + 29 + 31) / 3 = 32
(32 - 40.83) / 8.13 = -1.09
```

[![점들이 원래 나이에서 스케일된 나이로 미끄러지는 영상](../assets/clip.gif)](../assets/clip.mp4)

*파란색은 train이고 주황색은 test입니다. 빈칸(gap)은 train median(중앙값)으로 채우고 모든 점은 train 숫자로 스케일됩니다. 초록 세모는 train 평균인 0입니다.*

![train에서 배우고 test에 다시 쓰는 흐름](../assets/diagram-fit-on-train.gif)

*test 행(Test rows, 노란색)은 train 행(Train rows, 파란색)에서 배운 숫자를 받기만 하고 바꾸지 못합니다.*

![원래 열이 특성이 되는 과정](../assets/diagram-columns-to-features.gif)

*원래 열(회색) 하나가 모델이 쓸 수 있는 열(초록색) 하나 이상이 됩니다. New age flag는 새로 만든 나이 표시입니다.*

![train과 test 행의 비교와 정직한 평균과 누수된 평균](../assets/fig-leak-gap.gif)

*왼쪽에서 파란색은 train 나이이고 주황색은 test 나이입니다. 오른쪽에서 파란 막대는 정직한 값(honest)이고 주황 막대는 누수된 값(leaky)입니다. 모든 행으로 맞추면 test 평균이 -1.93에서 -1.09로 끌려 올라와서 차이가 가려집니다.*

<details><summary>The math (optional)</summary>

표준화는 `z = (x - mean) / std`를 씁니다. std(위에서 퍼짐이라고 부른 값)는 평균과의 차이를 제곱해 평균 낸 뒤 제곱근을 구한 값입니다. mean과 std 모두 빈칸을 train median으로 채운 뒤 train 행에서 구합니다.

</details>

## 만들기

train 행에서 배우고 train과 test 둘 다에 적용합니다.

```python
# fit_numeric([20, nan, 30, 40])
# -> median 30, mean 30, std 7.07
def fit_numeric(x):
    med = np.nanmedian(x)                   # 30, the gap is skipped
    filled = np.where(np.isnan(x), med, x)  # 20, 30, 30, 40
    return {"median": med, "mean": filled.mean(), "std": filled.std()}

# apply_numeric(those numbers, [40]) -> (40 - 30) / 7.07 = 1.41
def apply_numeric(p, x):
    return (np.where(np.isnan(x), p["median"], x) - p["mean"]) / p["std"]
```

`transform()`은 스케일된 나이와 train 도시마다 열 하나와 나이 표시를 쌓습니다. 처음 보는 도시는 전부 0이 되고 빈 도시는 train에서 가장 흔한 도시를 받습니다.

```bash
cd ai-engineering-in-motion
python3 -m pytest phases/04-data-engineering/02-preprocessing-and-features -q
python3 phases/04-data-engineering/02-preprocessing-and-features/code/main.py
```

## 실제 도구로 보기

scikit-learn은 이것을 `SimpleImputer`와 `StandardScaler`와 `OneHotEncoder`를 묶은 `ColumnTransformer`로 줍니다. train 분할에만 `fit`을 부르고 둘 다에 `transform`을 부른 다음 `transform()`과 비교해 보세요.

Sources: [scikit-learn preprocessing](https://scikit-learn.org/stable/modules/preprocessing.html),
[common pitfalls](https://scikit-learn.org/stable/common_pitfalls.html).

## 결과물

`outputs/skill-no-leak-preprocessing.md`는 모델을 학습하기 전에 누수를 잡아내는 점검 목록입니다.

## 연습 문제

1. `code/main.py`의 `AGE`를 읽고 빈칸은 45로 세세요. `FLAG_AT`을 45에서 40으로 내리면 나이 표시가 몇 개 바뀝니까?
2. train 나이가 10, 빈칸, 20, 30입니다. 빈칸을 채우고 test 나이 34를 스케일하세요. 퍼짐은 7.07입니다.
3. test 행 하나가 나이 41이고 도시는 train에 없던 곳입니다. 평균 45와 퍼짐 6.73을 쓰면 `transform()`은 어떤 숫자 다섯 개를 돌려줍니까?

<details><summary>정답</summary>

1. 한 개입니다. 40 이상 45 미만인 나이는 41뿐이라서 표시가 6개에서 7개로 늘어납니다.
2. 빈칸은 중앙값 20으로 채우고 평균은 20입니다. (34 - 20) / 7.07 = 1.98입니다.
3. -0.59, 0, 0, 0, 0입니다. 나이는 (41 - 45) / 6.73이고 맞는 도시 열이 없으며 41은 45보다 작습니다.

사이트 미션: 여전히 다릅니다. 정직한 평균은 3.53이고 누수된 평균은 1.41입니다. 이번에는 test 나이가 58, 47, 52라서 train 평균보다 위에 있습니다.

</details>
