# 처음부터 만드는 SQL (SQL From Scratch)

> SELECT로 표에 질문하고 WHERE와 JOIN과 GROUP BY를 직접 만들어 무슨 일을 하는지 봅니다.

**유형:** 만들기   **선수 지식:** Python 조금   **시간:** 약 15분

![처음부터 만드는 SQL (SQL From Scratch) 표지 그림](../assets/cover.jpg)

*AI로 만든 그림 (Z-Image Turbo)*

## 쉽게 말하면

SQL 질의는 행으로 이루어진 표에 질문을 하는 것이에요. join은 학생 번호가 적힌 출석부에 각 번호의 이름을 적은 다른 종이를 이어 붙이는 것처럼 두 표를 같은 id로 연결해요.

점수 옆에 이름을 적으려면 번호마다 두 번째 종이에서 찾아봐요. 그다음 group by는 같은 이름의 행을 한 더미로 모으고 더미마다 세거나 평균을 내서 이름마다 답 하나를 얻어요.

## 핵심 용어

- **Table**: 데이터를 행과 열로 늘어놓은 것으로 행 하나가 기록 하나입니다.
- **Join**: 두 표에서 key 열의 값이 같은 행끼리 이어 붙입니다.
- **Group by**: 값이 같은 행을 한 더미로 모아 더미마다 결과 하나를 만듭니다.
- **NULL**: 비어 있는 값입니다. 0이 아니며 이 값과의 비교는 참이 되지 않습니다.
- **Index**: 한 번 만들어 두는 찾기표입니다. join이 모든 쌍을 확인하지 않고 짝을 찾게 해 줍니다.

## 문제

학습 데이터가 표 두 개에 나뉘어 있습니다. 길이가 적힌 리뷰 표와 레이블 이름 표입니다. 긍정 리뷰와 부정 리뷰 중 어느 쪽이 더 길까요? 표 하나만 봐서는 답을 알 수 없습니다.

## 개념

AI 데이터는 대부분 표에 있고 거르기, 잇기, 묶기, 세기 네 가지로 대부분의 질문에 답할 수 있습니다.

[![리뷰가 레이블 더미로 날아가며 개수가 늘어나는 영상](../assets/clip.gif)](../assets/clip.mp4)

*리뷰마다 자기 레이블을 찾아 더미에 떨어집니다. 레이블이 없는 리뷰 하나는 빠집니다.*

![SELECT 하나의 네 단계](../assets/diagram-select-steps.gif)

*FROM, JOIN, GROUP BY를 거쳐 COUNT와 AVG가 나옵니다.*

![join이 각 행을 index에서 찾는 방법](../assets/diagram-join-lookup.gif)

*짝이 없는 행은 빼거나 빈 채로 남깁니다.*

![레이블마다 리뷰 수와 평균 낱말 수](../assets/fig-group-by-label.gif)

*긍정 리뷰가 가장 많고 부정 리뷰가 가장 깁니다.*

<details><summary>The math (optional)</summary>

리뷰는 13개이고 그중 12개가 레이블과 짝이 맞습니다. 마지막 리뷰가 없는 레이블 9를 가리키기 때문입니다. 긍정은 행이 5개이지만 길이 하나가 비어 있어서 `COUNT(*)`는 5이고 `COUNT(words)`는 4입니다. 평균은 (12 + 8 + 15 + 9) / 4 = 11.0입니다.

부정의 평균은 (31 + 40 + 35 + 28) / 4 = 33.5이고 중립은 (25 + 22 + 18) / 3 = 21.7입니다. 모든 행 쌍을 확인하면 13 × 3 = 39번 비교하지만 index 하나를 만들고 13번 찾으면 3 + 13 = 16번입니다.

</details>

## 만들기

실제 표 두 개와 질의 하나입니다.

```text
samples (5 of 13 rows)          labels
sid  words  label_id            label_id  name
1    12     1                   1         positive
2    31     2                   2         negative
4    25     3                   3         neutral
12   NULL   1
13   14     9
```

```sql
SELECT l.name, COUNT(*), AVG(s.words) FROM samples s
JOIN labels l ON s.label_id = l.label_id
GROUP BY l.name ORDER BY l.name;
```

```text
name      COUNT(*)  AVG(s.words)
negative  4         33.5
neutral   3         21.666666666666668
positive  5         11.0
```

`COUNT(*)`는 모든 행을 세고 `COUNT(words)`는 `words`가 빈 행을 빼고 셉니다. 긍정은 5와 4입니다.
`GROUP BY` 앞에 `WHERE s.words <= 20`을 넣으면 중립 1개(18.0)와 긍정 4개(11.0)만 남습니다.
NULL과의 비교는 참이 되지 않아서 빈 행은 빠집니다.

13번 행은 없는 레이블 9를 가리킵니다. `JOIN`(inner join)은 이 행을 버리고 `LEFT JOIN`은 이름을 비운 채 남깁니다.

`join`은 같은 일을 Python으로 합니다.

```python
def where(rows, keep):  # WHERE: keep the rows for which keep(row) is true
    return [r for r in rows if keep(r)]

def join(left, right, key, keep_left=False):  # left = samples, right = labels, key = "label_id"
    index = {}
    for r in right:  # look-up table: key value -> rows of the right table
        index.setdefault(r[key], []).append(r)  # setdefault starts an empty list for a new key
    out = []
    for row in left:
        matches = index.get(row[key], [])
        out += [{**row, **r} for r in matches]  # {**row, **r} merges the two rows into one
        if not matches and keep_left:  # LEFT JOIN keeps the row and leaves the right columns empty
            out.append({**{c: None for r in right[:1] for c in r}, **row})
    return out

LABEL_OF = [1, 2, 1, 3, 2, 1, 3, 2, 1, 3, 2, 1, 9]  # label of each review; the mission edits the last one
```

`group_stats`는 빈 값을 건너뛰고 더미마다 평균을 냅니다. 테스트는 이 결과를 `sqlite3`의 진짜 SQL과 비교합니다.

```bash
cd ai-engineering-roadmap-guide
python3 -m pytest phases/02-programming-fundamentals/02-sql-from-scratch -q
python3 phases/02-programming-fundamentals/02-sql-from-scratch/code/main.py  # "sql :" is SQLite, "mine:" is our Python
```

## 실제 도구로 보기

Python은 SQLite를 `sqlite3`로 함께 제공하므로 서버가 필요 없습니다.

Sources: [SQLite SELECT syntax](https://www.sqlite.org/lang_select.html),
[the sqlite3 module](https://docs.python.org/3/library/sqlite3.html).

## 결과물

`outputs/skill-sql-sanity-check.md`는 join과 group by에서 사라진 행과 이중 계산과 NULL 함정을 점검합니다.

## 연습 문제

1. 20낱말 이하인 리뷰 수를 예측한 다음 아래 첫 줄을 실행하세요.
2. 둘째 줄을 실행하고 어느 행의 이름이 비는지 말하세요.
3. `labels`에서 시작하는 LEFT JOIN으로 리뷰가 없는 레이블을 찾는 SQL을 쓰세요. 이 표에는 그런 레이블이 없어서 빈 결과가 나옵니다.

```python
# add at the end of code/main.py
print(len(where(SAMPLES, lambda r: r["words"] is not None and r["words"] <= 20)))  # exercise 1
print(join(SAMPLES, LABELS, "label_id", keep_left=True))  # exercise 2
```
