# 수집과 정리 (Collect and Clean)

> 사이트 규칙을 지켜 데이터를 모으고 모델에 넣기 전에 정해진 규칙으로 고칩니다.

**유형:** 만들기   **선수 지식:** 기본 Python(list, dict, 함수). 여기서는 가르치지 않습니다   **시간:** 약 15분

![수집과 정리 (Collect and Clean) 표지 그림](../assets/cover.jpg)

*AI로 만든 그림 (Z-Image Turbo)*

## 쉽게 말하면

데이터 정리는 설문 답을 더해 계산하기 전에 설문지를 손보는 일과 같아요. 한 학생은 나이에 "n/a"라고 적었고 다른 학생은 사람이 가질 수 없는 나이를 적었고 설문지 한 장은 두 번 제출됐어요.

시트를 그대로 더하면 두 번 낸 설문지는 두 번 세어지고 말도 안 되는 나이 때문에 평균이 끌려 올라가요. 정리 규칙은 같은 문제를 매번 같은 방식으로 고쳐서 나중에 아무도 짐작할 필요가 없게 해요.

## 핵심 용어

- **robots.txt**: 사이트가 자동 방문자에게 허용하는 경로를 적어 둔 파일입니다. 예의 바른 수집기는 가장 먼저 읽습니다.
- **Duplicate**: 똑같이 반복된 행입니다. 사본을 모두 두면 사실 하나가 두 번 세어집니다.
- **Missing value**: 빈 값(결측)이며 쓸 수 있는 답이 없는 칸입니다. 비워 두고 0으로 바꾸지 않습니다.
- **Normalise**: 같은 것에 철자 하나만 씁니다. 도시 이름의 빈칸과 대소문자 차이가 하나의 이름이 됩니다.

## 문제

모델은 표에 적힌 것을 실수까지 그대로 배웁니다. 이 표에는 반복된 행과 숫자 자리에 들어간 글자와 410이라는 나이가 있고 두 도시 이름이 네 가지로 적혀 있습니다. 무엇을 바꿨는지 숨기지 않고 어떻게 고칠 수 있을까요?

## 개념

수집은 어떤 데이터가 존재하는지를 정하고 정리는 그 데이터를 믿을 수 있는지를 정합니다.

[![지저분한 표가 한 단계씩 고쳐지는 영상](../assets/clip.gif)](../assets/clip.mp4)

*초록 칸은 방금 바뀐 칸이고 분홍 줄은 지운 중복(repeat removed)입니다. blank는 빈칸이라는 뜻입니다.*

![페이지를 가져오기 전에 robots.txt에 묻는 흐름](../assets/diagram-polite-fetch.gif)

*허용되면(yes) 가져오고(Fetch, 초록) 아니면 멈춥니다(Stop, 빨강).*

![순서대로 이어지는 네 가지 정리 단계](../assets/diagram-cleaning-steps.gif)

*보라색 단계마다 규칙 하나를 모든 행에 적용합니다. 중복 지우기(Drop repeats), 글자를 숫자로(Text to numbers), 불가능한 나이 비우기(Impossible ages), 도시 철자 하나로(One spelling)입니다.*

![단계마다 행 수와 결측 나이와 도시 철자 수의 변화](../assets/fig-counts-by-step.gif)

*회색은 행 수(rows), 주황은 결측 나이(missing ages), 파랑은 도시 철자 수(city spellings)입니다. 문제가 글자 뒤에 숨어 있다가 드러나서 결측 나이가 0에서 3으로 늘어납니다.*

```text
나이: 34, n/a, 29, 410, -1

잘못된 나이를 어떻게 하느냐에 따른 평균
그대로 두면: (34 + 29 + 410 - 1) / 4 = 118
0으로 적으면: (34 + 29 + 0 + 0 + 0) / 5 = 12.6
결측으로 두면: (34 + 29) / 2 = 31.5
```

마지막 값만 실제 나이로 구한 평균입니다.

<details><summary>The math (optional)</summary>

원래 표는 6행입니다. 반복된 행을 지우면 5행이 남습니다. 나이 `"n/a"`와 `"410"`과 `"-1"`은 모두 결측이 되어서 결측 나이가 0에서 3으로 늘어납니다. 네 가지로 적힌 도시 이름(`" Seoul"`, `"busan"`, `"SEOUL "`, `"Busan"`)은 Seoul과 Busan 두 이름으로 모입니다.

정리는 idempotent합니다. `clean(clean(x)) == clean(x)`이므로 pipeline을 다시 돌려도 안전합니다.

</details>

## 만들기

robots.txt는 글자로 된 파일이라 직접 짧게 써 놓고 인터넷 없이 확인할 수 있습니다. 페이지를 내려받은 뒤에는 `main.py`의 `titles(html)`이 `<h2>` 제목 안에 있는 링크의 글자를 읽습니다.

```python
from urllib import robotparser  # built into Python, reads robots.txt

def can_fetch(robots_txt, url, agent="learner"):  # agent: your collector's name
    rp = robotparser.RobotFileParser()
    rp.parse(robots_txt.splitlines())  # one rule per line
    return rp.can_fetch(agent, url)

rules = "User-agent: *\nDisallow: /private/"
can_fetch(rules, "https://example.com/blog/a")     # True
can_fetch(rules, "https://example.com/private/a")  # False
```

`clean(rows)`는 작은 함수 네 개를 순서대로 돌립니다. 읽을 수 없는 칸은 `None`이 됩니다. 도시 하나는 처음부터 비어 있습니다.
`clean`은 두 번 돌려도 한 번 돌린 표와 같습니다.

```python
RAW = [
    {"id": 1, "age": "34", "city": " Seoul"},
    {"id": 2, "age": "n/a", "city": "busan"},
    {"id": 2, "age": "n/a", "city": "busan"},
    {"id": 3, "age": "29", "city": "SEOUL "},
    {"id": 4, "age": "410", "city": None},
    {"id": 5, "age": "-1", "city": "Busan"},
]

def drop_duplicates(rows):  # 6 rows -> 5: keep a row only if no earlier row is the same
    return [r for i, r in enumerate(rows) if r not in rows[:i]]

def to_number(text):  # "34" -> 34.0, "n/a" -> None
    try:                 # if float() fails, run the except part
        return float(text)
    except (TypeError, ValueError):
        return None

def valid_age(x):  # 34.0 -> 34.0, 410.0 -> None
    return x if x is not None and 0 <= x <= 120 else None

def tidy_city(c):  # " Seoul" -> "Seoul"; strip: cut outer spaces; title: capital first letter
    return None if c is None else c.strip().title()
```

프로그램은 원래 표와 각 단계 뒤의 개수를 출력합니다.

```text
0 {'rows': 6, 'missing_ages': 0, 'missing_cities': 1, 'spellings': 4}
1 {'rows': 5, 'missing_ages': 0, 'missing_cities': 1, 'spellings': 4}
2 {'rows': 5, 'missing_ages': 1, 'missing_cities': 1, 'spellings': 4}
3 {'rows': 5, 'missing_ages': 3, 'missing_cities': 1, 'spellings': 4}
4 {'rows': 5, 'missing_ages': 3, 'missing_cities': 1, 'spellings': 2}
```

```bash
cd ai-engineering-roadmap-guide
python3 -m pytest phases/04-data-engineering/01-collect-and-clean -q
python3 phases/04-data-engineering/01-collect-and-clean/code/main.py
```

## 실제 도구로 보기

pandas에서는 `drop_duplicates`가 반복을 지우고 `to_numeric(errors="coerce")`가 숫자가 아닌 칸을 비웁니다. `str.strip().str.title()`은 앞뒤 빈칸을 지우고 단어 첫 글자를 대문자로 바꿉니다.

Sources: [RFC 9309, Robots Exclusion Protocol](https://www.rfc-editor.org/rfc/rfc9309),
[pandas missing data](https://pandas.pydata.org/docs/user_guide/missing_data.html).

## 결과물

`outputs/skill-clean-a-table.md`는 새 표를 모델에 넣기 전에 돌릴 점검 목록입니다.

## 연습 문제

1. 나이 `"120"`, `"121"`, `"30 years"` 가운데 정리한 뒤에도 남는 것은 무엇일까요? 손으로 따라가 보세요.
2. `code/main.py`에서 `<= 120`을 `<= 500`으로 바꾸세요. 결측 나이는 몇 개가 되고 나이의 평균은 얼마가 될까요?
3. `/private/` 대신 `/blog/`를 막는 규칙을 써 보세요. 예시 URL 두 개 가운데 어느 것을 가져와도 될까요?

<details><summary>정답</summary>

1. `"120"`만 남습니다. 120까지는 허용하고 121은 너무 크고 `"30 years"`는 숫자가 아닙니다.
2. 2개입니다. 410이 나이로 인정되기 때문입니다. (34 + 29 + 410) / 3 = 157.7입니다.
3. `"User-agent: *\nDisallow: /blog/"`입니다. 이제 `/private/a`는 되고 `/blog/a`는 안 됩니다.

사이트 미션: 4개입니다. `"-5"`는 숫자이지만 나이가 될 수 없습니다.

</details>
