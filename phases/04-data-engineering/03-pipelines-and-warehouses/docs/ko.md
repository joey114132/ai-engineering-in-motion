# 파이프라인과 웨어하우스 (Pipelines and Warehouses)

> 원본 파일을 질문할 수 있는 표로 옮기되 안전하게 다시 돌릴 수 있는 단계로 만듭니다.

**유형:** 만들기   **선수 지식:** 수집과 정리, 기본 SQL   **시간:** 약 15분

![파이프라인과 웨어하우스 (Pipelines and Warehouses) 표지 그림](../assets/cover.jpg)

*AI로 만든 그림 (Z-Image Turbo)*

## 쉽게 말하면

가게의 영수증은 매일 들어오고 매일 같은 단계를 거쳐 매출 요약이 돼요. pipeline은 그 일과를 적어 두어 매번 똑같이 돌게 한 것이에요.

손대지 않은 영수증을 먼저 보관하세요. 요약 규칙에 실수가 있으면 가게에 다시 가지 않고 규칙만 고친 다음 영수증으로 다시 만들면 돼요. 그다음 warehouse는 요약을 표로 저장해요.

## 핵심 용어

- **ETL**: extract, transform, load입니다. 코드에서 먼저 모양을 바꾸고 결과만 저장합니다.
- **ELT**: extract, load, transform입니다. 원본을 먼저 저장하고 데이터베이스 안에서 SQL로 모양을 바꿉니다.
- **Idempotent**: 두 번 돌려도 한 번 돌린 것과 결과가 같습니다.
- **Fact table**: 하루 지출처럼 측정된 사건이나 합계를 담은 표입니다.
- **Dimension table**: 사용자처럼 fact가 가리키는 이름을 담은 작은 표입니다.

## 문제

원본 구매 행 여섯 개가 들어오는데 금액 하나가 "x"입니다. 사용자별 일일 합계를 만들고 "사용자마다 얼마를 썼나?"를 질의 한 번으로 답하고 싶습니다. 내일 같은 작업을 다시 돌려도 아무것도 두 배가 되지 않아야 합니다.

## 개념

pipeline은 extract와 load와 transform을 다시 돌려도 해가 없게 쓴 것입니다.

```text
원본 행 (사용자, 금액, 날)
ana  10.5  1일  -> 남김
bo   x     1일  -> 거절, x는 0으로 셈
ana  4.5   1일  -> 남김
cy   7     2일  -> 남김
ana  4.5   2일  -> 남김
bo   3     2일  -> 남김

일별 합계 (6 - 1 = 5행이 합계 4개가 됨)
ana  1일: 10.5 + 4.5 = 15
ana  2일: 4.5
bo   2일: 3
cy   2일: 7

ana의 이틀 합계: 15 + 4.5 = 19.5
```

[![원본 행이 SQL을 지나 일별 합계가 되는 영상](../assets/clip.gif)](../assets/clip.mp4)

*원본 행(raw_events)의 파란 복사본이 SQL 관문에 닿습니다. 잘못된 행은 주황색으로 변해 떨어져 나가고 일별 합계(daily_spend) 네 개가 초록색으로 쌓입니다.*

![ETL은 적재 전에 ELT는 적재 후에 모양을 바꾼다](../assets/diagram-etl-vs-elt.gif)

*ELT는 원본을 그대로 남겨 둡니다(Load raw as it is, 노란색). 그래서 규칙만 고쳐서 원본부터 다시 돌릴 수 있습니다.*

![원본 표에서 fact 표로 가고 사용자 dimension과 만나는 흐름](../assets/diagram-warehouse-star.gif)

*fact(초록색)에는 숫자가 있고 dimension(파란색)에는 이름이 있습니다.*

![단계마다 남는 행 수와 사용자별 총지출](../assets/fig-rows-and-spend.gif)

*원본 행(raw rows) 여섯 개가 일별 행(daily rows) 네 개와 사용자(users, 주황색) 셋이 됩니다. 오른쪽은 사용자별 총지출입니다.*

<details><summary>The math (optional)</summary>

(user, day) 묶음마다 `total`은 0보다 큰 금액의 합입니다. 사용자별로 다시 더하면 ana는 19.5이고 bo는 3이고 cy는 7입니다. SQL 작업과 Python 작업은 같은 일별 행 4개를 만듭니다.

</details>

## 만들기

파일을 batch 이름표와 함께 손대지 않고 적재합니다. batch를 다시 적재하면 교체되므로 다시 돌려도 행이 중복되지 않습니다.

```python
import csv, io

# load_raw(con, RAW_CSV, "b1") -> 6
# run it again: still 6 rows in raw_events, not 12
def load_raw(con, text, batch):
    con.execute("CREATE TABLE IF NOT EXISTS raw_events(batch TEXT, user TEXT, amount TEXT, ts TEXT)")
    con.execute("DELETE FROM raw_events WHERE batch = ?", (batch,))
    rows = list(csv.reader(io.StringIO(text)))[1:]  # skip the header line
    con.executemany("INSERT INTO raw_events VALUES (?, ?, ?, ?)", [(batch, *r) for r in rows])
    return len(rows)
```

변환은 원본에서 합계를 다시 만드는 SQL 문 하나라서 언제든 다시 돌릴 수 있습니다.

```python
# in: 6 raw rows, x casts to 0 and is dropped
# out: 4 daily rows such as (ana, 2026-01-01, 15.0)
con.execute("CREATE TABLE IF NOT EXISTS daily_spend(user TEXT, day TEXT, total REAL, PRIMARY KEY (user, day))")
con.execute("DELETE FROM daily_spend")
con.execute("INSERT INTO daily_spend SELECT user, ts, SUM(CAST(amount AS REAL)) "
            "FROM raw_events WHERE CAST(amount AS REAL) > 0 GROUP BY user, ts")
```

`etl_python()`은 같은 일을 Python으로 하고 `build_warehouse()`는 `dim_user`와 `fact_spend`를 더합니다.

```bash
cd ai-engineering-in-motion
python3 -m pytest phases/04-data-engineering/03-pipelines-and-warehouses -q
python3 phases/04-data-engineering/03-pipelines-and-warehouses/code/main.py
```

## 실제 도구로 보기

실제 pipeline에는 scheduler와 진짜 warehouse가 더해지지만 모양은 같습니다. 원본을 보관하고 변환한 다음 결과를 제공합니다. 같은 파일에서 `etl_python()`을 SQL 결과와 비교해 보세요.

Sources: [SQLite documentation](https://www.sqlite.org/docs.html),
[Python sqlite3](https://docs.python.org/3/library/sqlite3.html).

## 결과물

`outputs/skill-rerunnable-pipeline.md`는 pipeline이 원본을 남기고 다시 돌려도 견디는지 점검합니다.

## 연습 문제

1. 새 batch b2로 행 하나가 들어옵니다. 사용자는 bo이고 금액은 2이고 날은 2일입니다. 어떤 합계가 바뀝니까?
2. 새 규칙은 10보다 큰 금액도 거절합니다. ana의 합계를 구하세요. 파일을 다시 가져와야 합니까?
3. 하루에 한 행씩 있는 `dim_day` 표를 더합니다. 이 표는 몇 행이고 `fact_spend`는 날짜 대신 무엇을 담습니까?

<details><summary>정답</summary>

1. bo만 바뀝니다. 2일 합계가 3 + 2 = 5가 되고 전체 합계도 5입니다. 일별 행은 그대로 4개입니다.
2. 9입니다. 10.5가 거절되어 4.5 + 4.5만 남습니다. 파일은 다시 가져오지 않아도 됩니다. 원본 행이 남아 있으므로 SQL만 다시 돌립니다.
3. 2행입니다. `fact_spend`는 `dim_day`를 가리키는 날짜 id를 담습니다. `user_id`가 `dim_user`를 가리키는 것과 같습니다.

사이트 미션: `x` 행과 `-2` 행까지 2행이 거절됩니다. 원본은 7행으로 늘고 일별 합계 4개는 그대로입니다.

</details>
