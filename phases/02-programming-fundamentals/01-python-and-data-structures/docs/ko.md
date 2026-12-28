# 파이썬과 자료구조 (Python and Data Structures)

> dict와 heap과 작은 class로 자료 더미에서 중요한 것을 세어 보고 구조가 속도를 정하는 이유를 봅니다.

**유형:** 만들기   **선수 지식:** 기본 Python(변수, 함수, 반복문)   **시간:** 약 15분

![파이썬과 자료구조 (Python and Data Structures) 표지 그림](../assets/cover.jpg)

*AI로 만든 그림 (Z-Image Turbo)*

## 쉽게 말하면

dict는 표를 주면 코트를 내주는 보관소 창구처럼 key로 항목을 한 번에 찾아요. list는 옷걸이 줄 자체여서 이름표가 맞을 때까지 걸린 옷을 하나씩 지나가야 해요.

그래서 dict로 낱말을 세면 글이 길어져도 낱말이 바로 자기 칸으로 가므로 빠르게 유지돼요. 그다음 heap이 가장 많은 몇 개만 곁에 두어서 그중 가장 약한 것이 늘 먼저 나가요.

## 핵심 용어

- **List**: 항목을 순서대로 담은 것입니다. 하나를 찾으려면 하나씩 확인해야 합니다.
- **Dict**: key에서 value로 가는 표입니다. 아무리 커져도 key 하나를 찾는 데 한 걸음쯤 걸립니다.
- **Heap**: 가장 작은 항목이 항상 맨 앞에 오도록 늘어놓은 list입니다. 넣고 빼는 일이 빠릅니다.
- **Dataclass**: 이름 붙은 필드 묶음을 위한 Python class로 반복되는 코드를 대신 써 줍니다.
- **Big-O**: 자료가 늘 때 걸음 수가 얼마나 늘어나는지입니다. 상수라면 늘지 않습니다.

## 문제

모델의 학습 글에는 낱말이 수백만 개 있고 가장 흔한 몇 개를 알고 싶습니다. 모두 정렬해도 되지만 버릴 낱말까지 정렬하느라 시간이 더 걸립니다. 대신 무엇이 필요할까요?

## 개념

우리가 쓸 짧은 글입니다.

```text
the model reads the text and
the model writes the text then
the user reads the answer and
the model learns from the text
```

[![낱말이 도착할 때마다 막대가 자라고 순위가 바뀌는 영상](../assets/clip.gif)](../assets/clip.mp4)

*주황 막대가 방금 센 낱말입니다. 다른 낱말을 앞지르면 그 자리를 차지합니다.*

dict는 key 자체에서 저장할 칸을 계산하기 때문에 그 칸으로 곧장 갑니다.

![list 탐색과 dict 조회 비교](../assets/diagram-list-vs-dict.gif)

*낱말 1,000개가 있으면 list(빨강, look at items: 하나씩 보기)는 1,000번 확인할 수도 있고 dict(초록, jump straight: 곧장 가기)는 1번쯤이면 됩니다.*

![자료가 늘 때 하나를 찾는 걸음 수](../assets/fig-list-vs-dict.gif)

*가로축은 담은 항목 수, 세로축은 찾는 걸음 수입니다. list 탐색(list scan, 주황)만 자료가 늘수록 걸음이 늘어나고 dict 조회(dict lookup, 파랑)는 1걸음 그대로입니다.*

이제 가장 많이 나온 3개만 남깁니다. 가장 약한 것이 heap 맨 위에 있다가 네 번째가 들어오면 빠집니다.

```text
heap: the 8, model 3, reads 2
text 3이 들어옴 -> reads 2가 빠짐
and 2가 들어옴  -> and 2가 빠짐
나머지는 1이라 들어왔다 바로 빠짐

top 3: the 8, model 3, text 3
```

횟수가 같으면 알파벳이 앞선 낱말이 이깁니다. 그래서 model이 text를 앞섭니다.

![낱말이 dict와 heap을 거쳐 상위 3개가 되는 흐름](../assets/diagram-words-to-top-k.gif)

*dict로 횟수를 세고(dict counts) 크기 3의 heap에 가장 많은 낱말만 남깁니다(heap keeps the best 3). 보라가 두 단계이고 초록이 결과 top 3입니다.*

heap의 규칙은 하나입니다. 어떤 항목도 자기 부모보다 작지 않습니다. 칸 번호는 0부터 세고 `i`번 칸의 자식은 `2i+1`번과 `2i+2`번입니다.

```text
slot:  0  1  2  3  4
item:  1  3  2  7  5
0번 칸의 자식은 1번과 2번
1번 칸의 자식은 3번과 4번
```

<details><summary>The math (optional)</summary>

항목은 heap의 높이만큼만 위아래로 움직입니다. 항목이 n개면 약 `log n`번입니다. 서로 다른 낱말 n개 중 k개만 남기면 비용은 약 `n log k`이고 모두 정렬하면 `n log n`입니다.

</details>

## 만들기

```python
def count_words(words):  # ["a", "b", "a"] -> {"a": 2, "b": 1}
    counts = {}  # an empty dict
    for w in words:
        counts[w.lower()] = counts.get(w.lower(), 0) + 1  # 0 if the word is new
    return counts

def push(self, x):  # inside class Heap; self.a is the list: push 1 into [2, 3] -> [1, 3, 2]
    a = self.a
    a.append(x)
    i = len(a) - 1
    while i and a[i] < a[(i - 1) // 2]:  # swap up while smaller than the parent
        a[i], a[(i - 1) // 2] = a[(i - 1) // 2], a[i]
        i = (i - 1) // 2

print("top 3:", top_k(TEXT.split(), 3))  # top 3: [('the', 8), ('model', 3), ('text', 3)]
```

`Entry`는 낱말과 횟수를 묶은 frozen dataclass입니다. `top_k`는 항목을 넣고 가장 약한 것을 꺼냅니다.

```bash
cd ai-engineering-roadmap-guide
python3 -m pytest phases/02-programming-fundamentals/01-python-and-data-structures -q
python3 phases/02-programming-fundamentals/01-python-and-data-structures/code/main.py
```

## 실제 도구로 보기

`Heap`은 `heapq.heappush`와 비교하고 `top_k`는 `collections.Counter.most_common`과 비교해 보세요.

Sources: [The Python Tutorial](https://docs.python.org/3/tutorial/),
[heapq](https://docs.python.org/3/library/heapq.html).

## 결과물

`outputs/skill-pick-a-structure.md`는 세기와 찾기와 순위 매기기 작업에 list, dict, set, heap 중 무엇을 쓸지 고릅니다.

## 연습 문제

1. `b a c a b a d c`의 상위 2개를 손으로 찾아보세요.
2. heap `1 3 2 7 5`에 0을 손으로 넣어 보세요. 0은 어디에 도착하나요?
3. `code/main.py` 맨 끝에 아래를 더하고 실행하세요. 두 시간을 비교해 보세요.

```python
import timeit
counts = count_words([f"w{i}" for i in range(100_000)])  # w0, w1, ... w99999
pairs = list(counts.items())
print("list", timeit.timeit(lambda: scan_steps(pairs, "w99999"), number=100))
print("dict", timeit.timeit(lambda: "w99999" in counts, number=100))
```

<details><summary>정답</summary>

1. a(3번), 그다음 b입니다. b와 c는 2번으로 같고 b가 알파벳에서 앞섭니다.
2. 맨 위입니다. 5번 칸에서 시작해 2, 1과 차례로 자리를 바꿔 0 3 1 7 5 2가 됩니다.
3. dict가 수천 배 넘게 빠릅니다. 정확한 시간은 컴퓨터마다 다릅니다.

사이트 미션: 2번씩 나온 "and"와 "reads"가 들어옵니다.

</details>
