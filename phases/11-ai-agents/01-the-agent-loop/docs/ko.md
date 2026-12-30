# 에이전트 루프 (The Agent Loop)

> 모델이 도구를 부르고 결과를 읽고 스스로 멈추거나 제한에서 멈추는 루프를 만들어 봅니다.

**유형:** 만들기   **선수 지식:** 파이썬 함수   **시간:** 약 15분

![에이전트 루프 (The Agent Loop) 표지 그림](../assets/cover.jpg)

*AI로 만든 그림 (Z-Image Turbo)*

## 쉽게 말하면

agent는 도움을 요청할 줄 아는 언어 모델이에요. 계산기를 든 학생을 떠올려 보세요. 학생은 키를 누르고 화면을 읽고 키를 더 누르거나 답을 적어요. 이 순환은 학생이 다 됐다고 말할 때까지 반복돼요.

선생님은 시도 횟수에도 상한을 두어서 막힌 학생이 끝없이 키를 누르지 못하게 해요.

## 핵심 용어

- **Agent**: 모델이 행동을 고르고 그 결과를 보고 답할 수 있을 때까지 반복하게 하는 프로그램입니다.
- **Tool**: agent가 부를 수 있는 함수입니다. 날씨 조회가 한 예이고 모델은 이름과 인자로 요청합니다.
- **Schema**: tool의 이름과 인자를 자료형과 함께 적은 설명입니다. 모델이 바르게 요청하도록 보여 줍니다.
- **Step limit**: 루프가 돌 수 있는 횟수의 절대 상한입니다. 여기에 닿으면 프로그램이 루프를 멈춥니다.

## 문제

사용자가 두 도시 중 어디가 더 따뜻한지 묻습니다. 모델 혼자서는 오늘 날씨를 알 수 없으므로 tool에 물어 답을 읽고 두 번째 도시를 다시 물어야 합니다. 결과가 나올 때마다 무엇을 할지는 누가 정하고 언제 멈출까요?

## 개념

agent는 tool 요청을 실행하고 결과를 되돌려 주는 루프 안에 들어 있는 모델입니다.

```text
질문: Oslo와 Rome 중 어디가 더 따뜻한가?

1단계  모델: weather(Oslo)  tool: 3 C
2단계  모델: weather(Rome)  tool: 14 C
3단계  모델이 14 > 3을 보고 "Rome"이라고 답함
tool 호출 2번 + 답 1번 = 3단계

같은 것만 묻는 모델, 상한 4
1~4단계: weather(Oslo), 매번 3 C
그다음 코드가 멈추고 답은 없음
```

[![루프가 도구를 두 번 부르고 답하는 영상](../assets/clip.gif)](../assets/clip.mp4)

*모델의 요청은 파란색, tool의 답은 갈색, 최종 답(FINAL)은 초록색입니다.*

![에이전트 루프](../assets/diagram-agent-loop.gif)

*모델(Model, 파란색)이 tool(노란색)을 부르고 결과(result)를 읽은 뒤 최종 답(Final answer, 초록색)으로 끝냅니다.*

![함수에서 tool schema로](../assets/diagram-tool-schema.gif)

*함수(회색)에서 schema(파란색)가 만들어지고 호출은 실행하기 전에 확인을 거칩니다(초록색).*

![정상 실행과 멈추지 않는 실행](../assets/fig-runs.gif)

*파란색은 tool 호출이고 초록색은 최종 답입니다. 두 번째 실행은 step limit(주황색)이 호출 네 번 만에 멈춥니다.*

<details><summary>The math (optional)</summary>

기본값이 없는 매개변수는 필수입니다. `weather`에서는 `city`만 필수입니다. 자료형은 str이 string, int가 integer, float가 number, bool이 boolean으로 대응합니다.

검사는 `type(v) is want`를 쓰므로 `True`는 파이썬에서 1처럼 다뤄지더라도 integer 자리에서 거부됩니다.

</details>

## 만들기

`schema`는 함수 시그니처를 읽습니다. `call`은 요청을 schema와 대조하고 오류를 모델이 읽을 수 있는 글로 돌려줍니다.

```python
# schema(weather) -> name "weather", city: string, celsius: boolean, required ["city"]
def schema(fn):
    ps = inspect.signature(fn).parameters
    return {"name": fn.__name__, "description": inspect.getdoc(fn),
            "parameters": {"type": "object", "properties": {n: {"type": JSON_TYPE[p.annotation]} for n, p in ps.items()},
                           "required": [n for n, p in ps.items() if p.default is p.empty]}}
```

`run`은 모델이 최종 답을 내거나 step limit에 닿을 때까지 반복합니다.

```python
# run(TASK, scripted_model) -> "Rome is warmer ...", 3 steps
# run(TASK, stuck_model, max_steps=4) -> stopped, 4 steps
def run(task, model, max_steps=6, log=None):
    messages = [{"role": "user", "content": task}]
    for step in range(1, max_steps + 1):
        out = model(messages)
        if "final" in out:
            return {"answer": out["final"], "steps": step, "stopped": False}
        obs = call(out["tool"], out["args"])  # "Oslo: 3 C"
        messages += [{"role": "assistant", "content": json.dumps(out)}, {"role": "tool", "content": obs}]
        if log is not None:
            log.append({"step": step, "tool": out["tool"], "args": out["args"], "observation": obs})
    return {"answer": "stopped: step limit reached", "steps": max_steps, "stopped": True}
```

```bash
cd ai-engineering-in-motion
python3 -m pytest phases/11-ai-agents/01-the-agent-loop -q
python3 phases/11-ai-agents/01-the-agent-loop/code/main.py
```

## 실제 도구로 보기

호스팅 모델 API는 우리 것과 같은 schema를 받고 tool 이름과 인자로 답합니다. tool은 여전히 내 코드가 실행하고 결과를 돌려보냅니다. `scripted_model`을 실제 API 호출로 바꾸고 루프는 그대로 두면 됩니다.

Sources: [Anthropic tool use](https://docs.anthropic.com/en/docs/build-with-claude/tool-use),
[OpenAI function calling](https://platform.openai.com/docs/guides/function-calling),
[ReAct](https://arxiv.org/abs/2210.03629).

## 결과물

`outputs/skill-agent-loop-check.md`는 에이전트 루프에 step limit, 인자 검사, 다시 재생할 수 있는 로그가 있는지 살펴봅니다.

## 연습 문제

1. 모델이 한 단계에 한 도시씩 도시 4곳을 찾아본 뒤 답합니다. 상한은 적어도 얼마여야 합니까?
2. `def multiply(a: int, b: int = 2)`의 schema에서 필수 인자는 무엇이고 자료형은 무엇으로 적힙니까?
3. `code/main.py`의 맨 끝에 `print(call("weather", {"city": 5}))`를 더하세요. 무엇이 돌아옵니까?

<details><summary>정답</summary>

1. tool 호출 4번과 답 1번으로 5단계입니다. 상한은 적어도 5여야 합니다.
2. `b`에는 기본값이 있으므로 `a`만 필수입니다. 둘 다 "integer"로 적힙니다.
3. `error: city must be string`이 돌아옵니다. `call`이 자료형을 먼저 확인하고 글로 돌려주므로 모델이 읽고 다시 시도할 수 있습니다.

사이트 미션: 2단계 뒤에 "stopped: step limit reached"가 나옵니다. 두 도시의 온도는 이미 알았지만 답하려면 세 번째 단계가 필요했습니다. 상한이 너무 낮으면 멀쩡한 실행도 끊깁니다.

</details>
