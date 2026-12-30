# 챗봇 (A Chatbot)

> 기록을 직접 들고 단어를 스트리밍하고 턴마다 로그를 남기며 자르면 잊게 될 사실을 기억시키는 챗봇을 만듭니다.

**유형:** 만들기   **선수 지식:** 17/01 프롬프트 주입과 guardrail   **시간:** 약 15분

![챗봇 (A Chatbot) 표지 그림](../assets/cover.jpg)

*AI로 만든 그림 (Z-Image Turbo)*

## 쉽게 말하면

챗봇에는 기억이 없어요. 앱은 질문할 때마다 지금까지의 대화를 한 묶음으로 모델에게 건네요. 질문마다 낯선 사람에게 일기의 마지막 쪽들을 쥐여 주는 것과 같아요. 들어가지 않는 쪽은 빠지므로 오래된 쪽에 적힌 사실은 사라져요. 그 사실을 늘 같이 건네는 메모지에 적어 두면 남아요.

## 핵심 용어

- **Message history**: 앱이 새 질문마다 모델에게 보내는 이전 메시지 목록입니다.
- **System prompt**: 이전 메시지와 따로 매 호출에 함께 보내는 고정 지시입니다.
- **Context window**: 모델이 한 번의 호출에서 읽을 수 있는 최대 글의 양입니다. 넘으면 오래된 메시지를 버려야 합니다.
- **Streaming**: 답이 만들어지는 대로 단어씩 화면에 보내는 일입니다.
- **Pinned fact**: 앱이 직접 저장해 두었다가 매 호출마다 system prompt에 붙이는 사실입니다.

## 문제

사용자가 첫 메시지에서 이름을 말합니다. 여섯 번째 턴에 이름이 뭐냐고 묻습니다. 기록 한도 때문에 그 메시지는 이미 버려졌습니다. 봇은 뭐라고 답하고 어떻게 고쳐야 할까요?

## 개념

모델은 호출 사이에 아무것도 기억하지 않으므로 기록과 한도와 로그는 내 코드가 맡아야 합니다.

```text
4번째 턴, 한도 90자, 새 메시지부터

메시지                     글자  합계
"Why is the sky blue?"      20     20  담음
"Short answer coming up."   23     43  담음
"What is a token?"          16     59  담음
"Noted."                     6     65  담음
"I like tea."               11     76  담음
"Noted."                     6     82  담음
"Hi, my name is Mina."      20    102  멈춤

102는 90을 넘으므로 메시지 7개 중 6개만
보내고 이름은 그 안에 없음
```

[![메시지 막대가 쌓이고 모델이 보는 창이 이름을 지나 미끄러지는 영상](../assets/clip.gif)](../assets/clip.mp4)

*파란색은 나(you)이고 회색은 봇(bot)이고 상자는 모델이 보는 범위(what the model sees)입니다. 6번째 턴에는 이름이 상자 밖에 있습니다.*

![기록에서 로그까지 한 턴의 흐름](../assets/diagram-chat-turn.gif)

*앱이 기록을 보관하고(노란색) 자르고(Trim, 보라색) 모델을 부르고(파란색) 한 턴을 로그로 남깁니다(초록색).*

![자르면 잊고 고정하면 기억하는 흐름](../assets/diagram-pin-fact.gif)

*빨간색 길은 고정하지 않아서(no pin) 이름이 잘려 나갑니다. 초록색 길은 고정한(pin) 이름이 남습니다.*

![턴마다 보낸 글자 수와 한도](../assets/fig-history-window.gif)

*주황색 턴에서는 모델이 이름을 보지 못합니다. 점선은 한도(limit) 90자입니다.*

<details><summary>The math (optional)</summary>

여섯 턴은 차례로 기록 20, 37, 59, 82, 79, 78자를 보내고 메시지를 1, 3, 5, 6, 4, 5개 남깁니다. 6번째 턴에서 봇은 "I do not know your name."이라고 답합니다.

이름을 system prompt에 고정하면 6번째 턴에서 "Your name is Mina."라고 답합니다. 한도는 메시지에만 걸리고 system prompt는 그 위에 더해집니다.

</details>

## 만들기

가장 새 메시지부터 거꾸로 담다가 한도를 넘으면 멈춥니다. 답은 단어씩 스트리밍합니다.

```python
# messages of 20, 6 and 11 characters, limit 20 -> the 6 and the 11
def trim_history(messages, max_chars):
    kept, total = [], 0
    for msg in reversed(messages):  # newest first
        total += len(msg["content"])
        if total > max_chars:
            break
        kept.append(msg)
    return list(reversed(kept))

# list(stream("Your name is Mina.")) -> ["Your ", "name ", "is ", "Mina."]
def stream(reply):
    for word in re.findall(r"\S+\s*", reply):
        yield word
```

`chat_turn`은 자르고 가짜 모델을 부르고 `kept`와 `chars_in`과 `system_chars`와 `chars_out`과 `latency_ms`가 든 JSON 로그 한 줄을 남깁니다.

```bash
cd ai-engineering-in-motion
python3 -m pytest phases/18-real-world-ai-projects/01-a-chatbot -q
python3 phases/18-real-world-ai-projects/01-a-chatbot/code/main.py
```

## 실제 도구로 보기

`fake_model`을 제공자의 호출로 바꾸세요. FastAPI는 `stream`을 SSE 응답으로 보낼 수 있습니다.

Sources: [Claude streaming](https://docs.claude.com/en/docs/build-with-claude/streaming),
[OpenAI text guide](https://platform.openai.com/docs/guides/text),
[FastAPI StreamingResponse](https://fastapi.tiangolo.com/advanced/custom-response/).

## 결과물

`outputs/skill-chat-history-check.md`는 챗 루프가 자르기와 고정한 사실과 streaming과 로그를 갖췄는지 점검합니다.

## 연습 문제

1. 한도가 20자입니다. 메시지는 오래된 것부터 20자, 6자, 11자입니다. 어느 메시지를 보냅니까?
2. 6번째 턴에서 메시지 11개를 모두 더하면 160자입니다. 이름까지 보내는 가장 작은 `MAX_CHARS`는 얼마입니까?
3. 앱은 "my name is"라는 말을 읽을 때만 이름을 고정합니다. `main.py`에서 `"Hi, my name is Mina."`를 `"Hi, call me Mina."`로 바꿉니다. 고정하는 봇은 이제 이름을 물으면 뭐라고 답합니까?

<details><summary>정답</summary>

1. 11자와 6자를 보냅니다. 둘을 더하면 17자이고 20자까지 더하면 37자가 됩니다.
2. 160입니다. 이름이 가장 오래된 메시지라서 열한 개가 모두 들어가야 합니다.
3. "I do not know your name."입니다. "my name is"와 맞는 말이 없어서 고정한 것이 없습니다.

사이트 미션: 5번째 턴입니다. 남는 메시지는 1, 3, 5, 7, 8, 8개인데 5번째 턴의 메시지는 9개입니다.

</details>
