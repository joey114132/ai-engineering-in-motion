# 기억과 계획 (Memory and Planning)

> agent에게 맞는 사실을 꺼내 오는 기억과 단계를 순서대로 실행하고 실패해도 버티는 계획을 줘 봅니다.

**유형:** 만들기   **선수 지식:** 에이전트 루프   **시간:** 약 15분

![기억과 계획 (Memory and Planning) 표지 그림](../assets/cover.jpg)

*AI로 만든 그림 (Z-Image Turbo)*

## 쉽게 말하면

메시지 하나가 끝날 때마다 전부 잊는 agent는 수첩이 없는 요리사와 같아요. 수첩이 있으면 어제 배운 것을 찾아보고 레시피가 있으면 어느 단계가 먼저인지 알아요.

기억은 "내가 이미 아는 게 뭐지?"에 답하고 계획은 "다음에 뭘 하지, 한 단계가 실패하면 어떡하지?"에 답해요.

## 핵심 용어

- **Short-term memory**: 모델의 창 안에 들어가는 최근 메시지입니다. 오래된 것은 밀려납니다.
- **Long-term memory**: 대화 밖에 저장한 사실입니다. 질문에 필요할 때 agent가 찾아봅니다.
- **Recall**: 지금 질문에 중요한 저장된 사실을 찾아내는 일입니다.
- **Plan**: 단계의 목록입니다. 어떤 단계는 다른 단계가 먼저 끝나야 합니다.
- **Retry**: 실패한 단계를 포기하기 전에 다시 실행하는 것입니다.

## 문제

사용자가 한 번 Python을 선호한다고 말했고 일주일 뒤에 스크립트에 어떤 언어를 쓸지 묻습니다. agent는 옛 메시지를 모두 들고 다닐 수 없는데 그 사실을 어떻게 찾을까요? 그리고 계획의 한 단계가 실패하면 어떻게 될까요?

## 개념

recall은 저장된 사실마다 점수를 매기고 계획은 필요한 단계가 끝난 뒤에야 각 단계를 실행합니다.

```text
시간 4의 질문에서 세는 낱말:
language, user, prefer, script

"prefers Python over Java for scripts", 나이 4
겹침 user, prefer, script:  3 / 4 = 0.75
최신 보너스:  0.3 x 0.5 = 0.15
점수:  0.75 + 0.15 = 0.90

"likes short answers", 나이 1
겹침 user:  1 / 4 = 0.25
최신 보너스:  0.3 x 0.84 = 0.25
점수:  0.25 + 0.25 = 0.50

계획: load 성공, clean 성공, stats 성공,
train 실패, train 성공, report 성공
단계 5개, 실행 6번, 재시도 1번
```

[![계획의 단계가 켜지고 실패한 단계가 다시 도는 영상](../assets/clip.gif)](../assets/clip.mp4)

*초록색은 통과한 단계이고 주황색은 다시 시도하기 전에 실패한 train입니다. 아래에서 점수가 가장 높은 기억은 파란색이고 나머지는 회색입니다. 점수는 질문 끝에 "for scripts"를 붙였을 때의 값입니다.*

![기억을 꺼내는 과정](../assets/diagram-recall.gif)

*사실마다 점수를 매기고(파란색) 점수가 높은 두 개를 모델에 넘깁니다(초록색). 겹치는 낱말(share words)이 있어야 점수가 생깁니다.*

![의존 순서대로 실행되는 계획](../assets/diagram-plan.gif)

*report(초록색)는 train(노란색)과 stats(파란색)를 둘 다 기다립니다.*

![사실 점수와 계획 실행](../assets/fig-recall-and-plan.gif)

*왼쪽은 겹치는 낱말 점수(shared words, 파란색)에 최신 보너스(recent bonus, 초록색)를 더한 값입니다. 오른쪽에서 초록색은 통과, 주황색은 실패, 회색은 건너뜀입니다.*

<details><summary>The math (optional)</summary>

사실의 점수는 관련도에 최신도 보너스를 더한 값입니다. 관련도는 질문의 낱말 가운데 그 사실이 담은 낱말의 비율입니다. 보너스는 0.3 × 0.5^(나이 / 4)이므로 시간 단위 네 개마다 절반이 됩니다. 나이 4에서 0.15이고 나이 8에서 0.075입니다.

창은 낱말 수의 합이 예산에 들어가는 가장 최근 메시지를 남깁니다.

</details>

## 만들기

`Memory.scores`는 질문과 겹치는 정도에 먼저 점수를 주고 최신도에 나중에 줍니다. 겹치는 낱말이 없는 사실은 아무리 새것이어도 점수가 없습니다.

```python
# inside class Memory
# scores(question, now=4) -> 0.90 Python, 0.43 peanuts, 0.50 short answers
def scores(self, query, now, half_life=4.0):
    q, out = words(query), []
    for it in self.items:
        if rel := len(q & words(it["text"])) / len(q):  # 0 shared words: skipped
            out.append((rel + 0.3 * 0.5 ** ((now - it["t"]) / half_life), it["text"]))
    return out
```

`run_plan`은 의존 순서대로 단계를 하나씩 실행합니다. 실패한 단계는 다시 시도하고 필요한 단계가 끝내 성공하지 못한 단계는 건너뜁니다.

```python
# train fails once -> ("train", 1, "fail"), ("train", 2, "ok")
def run_plan(plan, acts, retries=1):
    ok, trace = set(), []
    for step in TopologicalSorter(plan).static_order():
        if not all(d in ok for d in plan[step]):  # a needed step never passed
            trace.append((step, 0, "skipped"))
            continue
        for attempt in range(1, retries + 2):     # 1 try + 1 retry
            try:
                acts[step]()
            except RuntimeError:
                trace.append((step, attempt, "fail"))
            else:
                trace.append((step, attempt, "ok"))
                ok.add(step)
                break
    return trace
```

```bash
cd ai-engineering-in-motion
python3 -m pytest phases/11-ai-agents/02-memory-and-planning -q
python3 phases/11-ai-agents/02-memory-and-planning/code/main.py
```

## 실제 도구로 보기

실제 agent는 사실을 embedding으로 벡터 데이터베이스에 저장하고 RAG 단계에서처럼 뜻으로 꺼냅니다. LangGraph는 agent를 우리 계획처럼 단계의 그래프로 나타냅니다.

Sources: [LangGraph documentation](https://langchain-ai.github.io/langgraph/),
[Python graphlib](https://docs.python.org/3/library/graphlib.html).

## 결과물

`outputs/skill-agent-memory-plan-check.md`는 agent의 기억과 계획에 recall 한계, 재시도, 막힌 단계가 있는지 살펴봅니다.

## 연습 문제

1. 어떤 사실이 질문의 낱말 4개 중 2개를 담고 나이가 시간 단위 8입니다. 점수는 얼마입니까?
2. `code/main.py`에서 `["train", "stats"]}`를 `["train", "stats"], "deploy": ["report"]}`로, `fail_train=1`을 `fail_train=9`로 바꾸세요. 건너뛰는 단계는 무엇입니까?
3. 메시지의 낱말 수가 오래된 것부터 3, 2, 4개입니다. 예산이 5이면 `window`는 무엇을 남깁니까?

<details><summary>정답</summary>

1. 0.5 + 0.3 x 0.25 = 0.575입니다. 나이 8이면 반감기가 두 번 지나서 보너스가 두 번 절반이 됩니다.
2. `report`와 `deploy`입니다. train이 두 번 실패하고 report는 train이, deploy는 report가 필요합니다. stats는 그대로 돕니다.
3. 가장 최근의 4낱말짜리만 남습니다. 2낱말짜리를 더하면 6으로 5를 넘습니다.

사이트 미션: 0.43과 0.50이 0.53과 0.54로 바뀝니다. 둘은 똑같이 한 낱말만 겹치고 나이만 다릅니다. 반감기가 길면 나이 차이가 거의 드러나지 않습니다.

</details>
