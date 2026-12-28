# 표와 그림 (Tables and Plots)

> 표를 읽고 묶어 봅니다. 그리고 평균만 보면 놓치는 것이 그림에서는 왜 보이는지 확인합니다.

**유형:** 만들기   **선수 지식:** 한꺼번에 계산하는 배열   **시간:** 약 15분

![표와 그림 (Tables and Plots) 표지 그림](../assets/cover.jpg)

*AI로 만든 그림 (Z-Image Turbo)*

## 쉽게 말하면

평균은 여러 값을 숫자 하나로 줄인 것이에요. 두 반이 같은 평균 점수를 받아도 한 반은 비슷한 학생들로 가득하고 다른 반은 우등생과 부진한 학생으로 갈라져 있을 수 있어요.

그림은 학생 모두를 한 장에 올려서 갈라진 모습을 바로 보여 줘요.

## 핵심 용어

- **Table**: 기록을 한 줄씩 늘어놓고 이름 붙은 항목마다 값을 하나씩 담은 것입니다.
- **CSV**: 한 줄에 한 행씩 쓰고 칸을 쉼표로 나눈 글 파일입니다.
- **Column**: 정확도처럼 이름 하나가 붙은 항목의 모든 값입니다.
- **Group by**: 모델 이름 같은 key로 행을 나누어 그룹마다 따로 다룹니다.
- **Distribution**: 한 열의 값이 어떻게 퍼져 있는지입니다. 퍼짐(spread)은 값이 평균에서 보통 얼마나 떨어져 있는지입니다.
- **Histogram**: 폭이 같은 구간마다 값이 몇 개인지 세어 막대로 그린 것입니다.

## 문제

AI 모델 두 개가 같은 시험을 여러 번 봤고 정확도는 정답을 맞힌 비율입니다. 시험 한 번이 실행 하나이고 표의 한 행이며 두 모델 모두 평균이 80퍼센트입니다.
17번 실행에는 점수가 없는데 두 모델은 똑같이 좋을까요?

```text
run,model,acc
1,A,0.77
2,B,0.60
3,A,0.79
4,B,0.98
...
17,B,
```

## 개념

데이터는 대부분 표로 옵니다. 점수를 작은 것부터 늘어놓으면 이렇습니다.

```text
A: 0.77 0.79 0.79 0.80 0.80 0.81 0.82 0.82
B: 0.60 0.61 0.62 0.63 0.97 0.98 0.99 1.00

A: 합 6.40, 6.40 / 8 = 0.80
B: 합 6.40, 6.40 / 8 = 0.80
```

[![같은 평균 막대 두 개에 실행이 점으로 떨어지는 영상](../assets/clip.gif)](../assets/clip.mp4)

*막대 두 개는 높이가 같습니다. 점을 찍으면 모델 A(파랑)는 모여 있고 모델 B(주황)는 낮은 실행과 높은 실행으로 갈립니다. 세로축은 정확도(accuracy)이고 0.5부터입니다.*

![표에서 그림까지의 흐름](../assets/diagram-table-to-picture.gif)

*숫자 하나가 필요하면 요약하고(Summary, 노랑) 값을 보려면 그림을 그립니다(Plot every run, 초록).*

![질문에 맞는 그림 고르기](../assets/diagram-pick-a-plot.gif)

*질문으로 그림을 고릅니다. 퍼진 모양은 히스토그램(How values spread, 파랑), 그룹 비교는 점을 찍은 막대(Compare groups, 초록), 시간에 따른 변화는 선(Change over time, 보라)입니다.*

![평균 막대와 모든 실행의 비교](../assets/fig-mean-vs-runs.gif)

*왼쪽은 같은 평균(mean)이고 오른쪽은 모든 실행(every run)이며 B(주황)가 두 무리로 갈립니다. 세로축은 0.5부터입니다.*

히스토그램은 0.60부터 1.00까지를 0.05씩 나눈 구간마다 점수를 센 것입니다.

```text
A: 0 0 0 3 5 0 0 0
B: 4 0 0 0 0 0 0 4
```

B의 점수를 작은 것부터 늘어놓으면 0.63에서 0.97로 건너뜁니다. 이 가장 큰 차이가 0.34이고 A는 0.02입니다.
퍼짐은 A가 0.016이고 B가 0.185입니다.

<details><summary>The math (optional)</summary>

모델 A의 점수 여덟 개를 더하면 6.40이라서 평균은 6.40 / 8 = 0.80입니다. 모델 B의 유효한 점수 여덟 개도 합이 6.40이라 0.80입니다. 빈 실행은 0으로 세지 않고 건너뛰기 때문입니다.

점수를 작은 것부터 늘어놓았을 때 이웃한 두 점수의 가장 큰 차이는 A가 0.02이고 B가 0.34입니다. A의 퍼짐은 0.02보다 작고 B의 퍼짐은 0.15보다 큽니다.

</details>

## 만들기

`read_table`은 열마다 배열 하나를 만듭니다. 빈 칸은 "숫자가 없음"이라는 표시인 NaN이 됩니다.
`group`은 NaN을 뺍니다. 0으로 세면 B의 평균이 낮아지기 때문입니다.

```python
def group(t: dict[str, np.ndarray], by: str, col: str) -> dict[str, np.ndarray]:
    # by="model", col="acc" -> {"A": 8 scores, "B": 8 scores}
    vals = t[col]
    # for each model name: its rows, and (&) not (~) blank
    return {str(k): vals[(t[by] == k) & ~np.isnan(vals)] for k in sorted(set(t[by]))}

def counts(v: np.ndarray, lo: float = 0.6, hi: float = 1.0, bins: int = 8) -> np.ndarray:
    # [0.61, 0.62, 0.97] -> [2 0 0 0 0 0 0 1]
    return np.histogram(v, bins=bins, range=(lo, hi))[0]

t = read_table(CSV)
high = where(t, t["acc"] > 0.9)  # keep only the rows above 0.9: runs 4, 8, 12, 16
```

모델별로 나누려면 `group(t, "model", "acc")`를 부릅니다. `summary`는 평균과 퍼짐을 주고 `biggest_gap`은 가장 큰 차이를 찾습니다.

```bash
cd ai-engineering-roadmap-guide
python3 -m pytest phases/03-python-for-ai/02-tables-and-plots -q
python3 phases/03-python-for-ai/02-tables-and-plots/code/main.py
```

## 실제 도구로 보기

pandas로 같은 표를 묶고 matplotlib으로 그립니다(`pip install pandas matplotlib`).

```python
import matplotlib.pyplot as plt
import pandas as pd
df = pd.read_csv(io.StringIO(CSV))  # add this block at the end of code/main.py, where io and CSV exist
print(df.groupby("model")["acc"].mean())
plt.scatter(df["model"], df["acc"])
plt.show()
```

Sources: [pandas groupby](https://pandas.pydata.org/docs/user_guide/groupby.html),
[matplotlib scatter](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.scatter.html).

## 결과물

`outputs/skill-plot-before-you-trust.md`는 결론을 쓰기 전에 요약표를 그림과 대조해 확인합니다.

## 연습 문제

1. 0.7과 0.9와 빈 값의 평균을 손으로 구해 보세요. 한 번은 빈 값을 건너뛰고 한 번은 0으로 셉니다.
2. 0.9를 넘는 실행은 모델마다 몇 개일까요? 세어 본 다음 아래 두 줄을 `code/main.py` 끝에 더해 확인하세요.
3. `code/main.py`의 `counts(v)`를 `counts(v, bins=4)`로 바꾸면 구간 하나의 폭이 0.1이 됩니다. 무엇이 아직 보이나요?

연습 2에 더할 두 줄입니다.

```python
t = read_table(CSV)
print(group(where(t, t["acc"] > 0.9), "model", "acc"))
```

<details><summary>정답</summary>

1. 건너뛰면 (0.7 + 0.9) / 2 = 0.80이고 0으로 세면 1.6 / 3 = 0.53입니다.
2. A는 없고 B는 0.97, 0.98, 0.99, 1.00의 네 개입니다.
3. A는 `[0 3 5 0]`, B는 `[4 0 0 4]`입니다. 가운데가 빈 B의 두 무리가 그대로 보입니다.

사이트 미션: (6.40 + 0.50) / 9 = 0.77입니다.

</details>
