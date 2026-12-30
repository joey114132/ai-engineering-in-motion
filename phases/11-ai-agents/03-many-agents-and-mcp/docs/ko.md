# 여러 에이전트와 MCP (Many Agents and MCP)

> agent 둘이 라운드 상한 안에서 서로의 일을 점검하게 하고 tool은 표준 서버 뒤에 두어 봅니다.

**유형:** 만들기   **선수 지식:** 기억과 계획   **시간:** 약 15분

![여러 에이전트와 MCP (Many Agents and MCP) 표지 그림](../assets/cover.jpg)

*AI로 만든 그림 (Z-Image Turbo)*

## 쉽게 말하면

편집자와 작가를 떠올려 보세요. 작가가 초안을 내면 편집자가 틀린 점을 적고 작가가 고쳐요. 몇 라운드 뒤에 편집자가 좋다고 하거나 마감이 와서 작업이 멈춰요.

tool은 복도에 놓인 공용 공구함과 같아요. 일꾼은 누구나 안에 뭐가 있는지 묻고 하나를 빌려 쓰는데 매번 같은 말로 해요.

## 핵심 용어

- **Multi-agent system**: 각자 맡은 일이 있는 agent 여럿이 서로에게 일을 넘기는 시스템입니다.
- **Critic**: 초안을 적어 둔 규칙과 대조해서 어긴 규칙을 모두 나열하는 agent입니다.
- **Round cap**: 작성자와 critic이 주고받을 수 있는 횟수의 하드 상한입니다.
- **MCP**: Model Context Protocol입니다. agent가 서버의 tool 목록을 보고 부르는 표준 방식입니다.
- **JSON-RPC**: MCP가 쓰는 메시지 형식입니다. 요청마다 method 이름과 id가 있고 응답이 그 id를 싣습니다.

## 문제

글도 쓰고 자기 글도 심사하는 agent 하나는 자기 글을 통과시키기 쉽습니다. 정해진 점검표를 가진 두 번째 agent는 더 많이 잡습니다. 하지만 agent 둘은 끝없이 다툴 수도 있고 팀마다 tool을 이어 붙이는 방식도 다릅니다.

## 개념

상한이 있는 작성자와 critic 루프는 두 번째 의견을 주고 MCP 서버는 모든 agent에게 tool을 찾고 부르는 한 가지 방법을 줍니다.

```text
과제: 8낱말 이하이고 Moon이 들어가야 함

1라운드  "Here is a long friendly note
          about the sea and its rhythm"
          12낱말, Moon 없음: 문제 2개
2라운드  "Tides follow the Moon's pull"
          5낱말, Moon 있음: 문제 0개, 통과

stubborn writer: 1, 2, 3라운드 모두 문제 2개
상한 3이 멈춰 세우고 통과하지 못함

tool 서버의 응답
tool이 잘 됨          result, isError false
tool이 돌다가 실패    result, isError true
없는 tool             error, 코드 -32602
```

[![작가 둘이 critic을 만나 하나는 통과하고 하나는 상한에 걸리는 영상](../assets/clip.gif)](../assets/clip.mp4)

*주황색 막대는 문제이고 얇은 초록색 막대는 문제가 없다는 뜻입니다. stubborn writer(고집 센 작성자)는 세 번째 라운드에서 멈춥니다(stopped at the cap).*

![작성자와 critic](../assets/diagram-writer-critic.gif)

*작성자(Writer, 파란색)가 쓰고 critic(노란색)이 문제를 적으면(feedback) 작성자가 고칩니다(초록색).*

![에이전트가 MCP 서버와 대화하는 모습](../assets/diagram-mcp.gif)

*agent(파란색)가 서버(초록색)에 tool 목록을 묻고 그다음 하나를 부르면 서버가 실행합니다(노란색).*

![라운드별 문제 수와 응답 세 가지](../assets/fig-rounds-and-replies.gif)

*왼쪽에서 초록색은 scripted writer이고 주황색은 stubborn writer입니다. 오른쪽에서 초록색은 잘 된 tool, 호박색은 실패한 tool, 주황색은 없는 tool입니다.*

<details><summary>The math (optional)</summary>

요청은 `{"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {...}}` 모양이고 응답은 같은 id를 싣습니다. JSON-RPC 오류 코드에서 -32601은 method를 찾을 수 없다는 뜻이고 -32602는 잘못된 매개변수라는 뜻이며 MCP는 없는 tool에 이것을 씁니다.

</details>

## 만들기

`critic`은 어긴 규칙을 모두 적습니다. 낱말 수는 tool 서버에 물어보고 서버의 `handle`은 요청마다 위의 세 응답 중 하나를 돌려줍니다.

```python
# critic("Tides follow the Moon's pull") -> [], accepted
def critic(draft):
    problems = []
    if int(call_tool("count_words", text=draft)) > LIMIT:  # LIMIT is 8
        problems.append(f"too long: limit is {LIMIT} words")
    if "Moon" not in draft:
        problems.append("missing the word Moon")
    return problems
```

`refine`은 작성자와 critic을 하드 상한과 함께 돌리고 모든 라운드를 `history`에 남깁니다.

```python
# refine(TASK, scripted_writer) -> accepted True, rounds 2
def refine(task, writer, max_rounds=3):
    history, problems = [], []
    for rnd in range(1, max_rounds + 1):
        draft = writer(task, problems)  # the writer sees the last problems
        problems = critic(draft)
        history.append({"round": rnd, "draft": draft, "problems": problems})
        if not problems:
            return {"accepted": True, "rounds": rnd, "history": history}
    return {"accepted": False, "rounds": max_rounds, "history": history}
```

```bash
cd ai-engineering-in-motion
python3 -m pytest phases/11-ai-agents/03-many-agents-and-mcp -q
python3 phases/11-ai-agents/03-many-agents-and-mcp/code/main.py
```

## 실제 도구로 보기

MCP 명세는 `tools/list`와 `tools/call`을 이 모양으로 정의하므로 명세를 따르는 서버라면 호환되는 agent가 어디서든 쓸 수 있습니다. 우리 응답의 필드를 명세 페이지와 비교해 보세요.

Sources: [MCP tools specification](https://modelcontextprotocol.io/specification/latest/server/tools),
[JSON-RPC 2.0](https://www.jsonrpc.org/specification),
[Model Context Protocol](https://modelcontextprotocol.io).

## 결과물

`outputs/skill-multi-agent-check.md`는 작성자와 critic 구성과 tool 서버에 라운드 상한, 오류 처리, 분명한 tool 설명이 있는지 살펴봅니다.

## 연습 문제

1. critic은 "The Moon pulls the sea twice a day"와 "Every day the moon pulls the sea up twice"에서 문제를 몇 개씩 찾습니까?
2. `count_words`를 글 없이 부르면 세 응답 중 무엇이 돌아옵니까?
3. `code/main.py`에서 `max_rounds: int = 3`을 `max_rounds: int = 1`로 바꾸세요. scripted writer는 통과합니까?

<details><summary>정답</summary>

1. 앞의 글은 Moon이 있는 8낱말이라 0개입니다. 뒤의 글은 9낱말이고 소문자 "moon"은 맞지 않아서 2개입니다.
2. isError가 true인 result입니다. tool은 있고 실행도 되었지만 글이 없어서 실패합니다.
3. 통과하지 못합니다. 첫 초안에 문제가 2개인데 고칠 라운드가 남지 않습니다.

사이트 미션: 3라운드이고 False입니다. 사실 문장에 "Moon's"가 있어서 매번 새 규칙을 어기고 작성자에게는 내놓을 다른 문장이 없습니다.

</details>
