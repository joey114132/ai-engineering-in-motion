# 프롬프트와 컨텍스트 창 (Prompts and Context Windows)

> 프롬프트를 실험처럼 시험하고 컨텍스트 창이 가득 차면 무엇이 버려지는지 봅니다.

**유형:** 만들기   **선수 지식:** 파이썬 기초   **시간:** 약 15분

![프롬프트와 컨텍스트 창 (Prompts and Context Windows) 표지 그림](../assets/cover.jpg)

*AI로 만든 그림 (Z-Image Turbo)*

## 쉽게 말하면

모델은 건네받은 종이에 적힌 것만으로 일해요. 같은 부탁도 말을 달리하면 결과가 달라질 수 있어서 몇 가지 사례에 시험해 보고 점수가 가장 높은 것을 골라요.

종이에는 크기 제한이 있어서 놓을 수 있는 장수가 정해진 책상과 같아요. 책상이 가득 찬 채 새 종이가 오면 가장 오래된 종이가 버려져요. 그 종이에만 적혀 있던 내용은 사라져요.

## 핵심 용어

- **Prompt**: 모델에 주는 글입니다. 지시와 예시와 질문이 들어 있습니다.
- **Evaluation**: 정답을 아는 사례에 prompt를 돌려 몇 개나 맞히는지 세는 일입니다.
- **Context window**: 모델이 한 번의 요청에서 읽고 쓸 수 있는 글의 최대 양입니다. prompt와 답을 합친 것입니다.
- **Trimming**: system message는 남기고 가장 오래된 메시지부터 버려서 대화를 창에 맞추는 일입니다.

## 문제

프롬프트의 말을 바꿨더니 답이 좋아 보이지만 질문은 하나만 해 봤습니다. 긴 대화에서는 어시스턴트가 갑자기 주문번호를 잊어버립니다. 바꾼 프롬프트가 정말 나은지는 어떻게 알 수 있고 그 번호는 어디로 갔을까요?

## 개념

프롬프트 변경은 시험이 그렇다고 말할 때만 인정되고 창 밖의 글은 모델에게 보이지 않습니다.

```text
prompt 시험, 사례 3개
bare 0개, polite 0개, strict 3개 맞음

대화: system message 3단어, 주문번호 6단어,
7단어짜리 잡담 10개, 질문 6단어
전체: 3 + 6 + 10 x 7 + 6 = 85단어
창에는 40단어까지 들어감

system message부터:          3
가장 새 메시지인 질문:       3 + 6 = 9
잡담 네 개:                  9 + 28 = 37
하나 더: 37 + 7 = 44, 40을 넘어서 멈춤
37단어가 남고 주문번호는 버려짐
```

[![대화 메시지가 도착하며 가장 오래된 것이 창에서 버려지는 영상](../assets/clip.gif)](../assets/clip.mp4)

*초록색은 system message, 주황색은 주문번호(버려지면 옅어짐), 파란색은 남은 메시지(kept), 회색은 버려진 메시지(dropped)입니다. 마지막에는 주문번호를 초록색 막대에 고정합니다.*

![프롬프트 시험: 답하기, 맞은 수 세기, 최고 고르기](../assets/diagram-prompt-test-loop.gif)

*한 가지만 바꾸고 같은 사례로 돌려서 점수가 가장 높은 것(Keep the best, 초록색)을 고릅니다.*

![system, 오래된 메시지, 새 메시지가 창을 두고 겨루는 모습](../assets/diagram-window.gif)

*system message(초록색)는 남고 가장 오래된 메시지(빨간색)부터 나갑니다.*

![예산별 prompt 점수와 남는 메시지 수](../assets/fig-prompt-scores-and-budget.gif)

*왼쪽에서는 strict만 통과합니다. 오른쪽의 주황색 점선은 주문번호(order number)가 드디어 들어가는 예산입니다.*

<details><summary>The math (optional)</summary>

prompt의 점수는 맞은 수를 사례 수로 나눈 것입니다. 남는 단어 수는 `s + m1 + m2 + ...`입니다. system message `s`를 먼저 넣고 가장 새 메시지부터 거꾸로 더합니다. 예산을 넘기 직전에 멈춥니다. 주문 메시지는 가장 오래된 메시지라서 대화 전체가 들어가는 예산 85부터 들어갑니다.

</details>

## 만들기

`call_model`은 진짜 AI가 아니라 정해진 규칙대로 답하는 가짜 모델입니다. `fit`은 system message를 남기고 가장 새 메시지부터 거슬러 올라갑니다.

```python
# score(PROMPTS["strict"]) -> 3, score(PROMPTS["bare"]) -> 0
def score(template):
    return sum(call_model(template.format(text=t)).strip() == want for t, want in CASES)

# fit(chat(), 40) -> 6 messages, 37 words
def fit(messages, budget):
    system, rest = messages[0], messages[1:]
    used = count(system["content"])  # 3
    if used > budget:
        raise ValueError(f"the system message alone is over the budget of {budget}")
    kept = []
    for msg in reversed(rest):  # newest first
        n = count(msg["content"])
        if used + n > budget:
            break
        kept.append(msg)
        used += n
    return [system] + kept[::-1], used
```

`pin`은 사실을 system message에 복사하고 `fit`은 그것을 버리지 않습니다.

```bash
cd ai-engineering-in-motion
python3 -m pytest phases/08-large-language-models/02-prompts-and-context-windows -q
python3 phases/08-large-language-models/02-prompts-and-context-windows/code/main.py
```

## 실제 도구로 보기

`call_model`을 실제 API 호출로 바꾸고 `count`를 제공 업체의 token 계산기로 바꿔 보세요. prompt별 점수를 비교한 다음 어떤 사실이 trimming에서 살아남는지 확인합니다.

Sources: [Anthropic prompt engineering](https://docs.anthropic.com/en/docs/build-with-claude/prompt-engineering/overview),
[context windows](https://docs.anthropic.com/en/docs/build-with-claude/context-windows),
[Lost in the Middle](https://arxiv.org/abs/2307.03172).

## 결과물

`outputs/skill-prompt-and-window-check.md`는 사례로 prompt를 시험하고 창이 무엇을 버리는지 확인해 줍니다.

## 연습 문제

1. 예산이 60이면 잡담은 몇 개 들어가고 모두 몇 단어를 씁니까?
2. `code/main.py`에서 `Which country is mentioned?`를 `Which country is mentioned? Name only.`로 바꾸세요. 이제 `bare`는 몇 점이고 이 시험에 대해 무엇을 알 수 있습니까?
3. 주문 메시지도 언제나 남긴다고 합시다. 예산이 40이면 잡담은 몇 개 들어갑니까?

<details><summary>정답</summary>

1. 7개입니다. system message와 질문이 9단어를 쓰고 51단어가 남습니다. 7 x 7 = 49이므로 모두 58단어입니다.
2. 3점으로 strict와 같습니다. `best`에 bare가 나오는 것은 목록에서 먼저 나오기 때문입니다. 동점이면 사례를 늘리거나 더 어렵게 만들어야 합니다.
3. 3개입니다. 늘 남는 메시지 세 개가 3 + 6 + 6 = 15단어를 쓰고 25단어가 남습니다. 3 x 7 = 21입니다. 사실 하나를 지키는 값은 잡담 한 개입니다.

사이트 미션: 84에서는 메시지 12개, 79단어가 남고 "I don't know"(모름)가 나옵니다. 85에서는 13개가 모두 들어가고 4417이 나옵니다.

</details>
