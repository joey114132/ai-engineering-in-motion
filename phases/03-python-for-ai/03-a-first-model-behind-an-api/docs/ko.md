# 첫 모델을 API로 내놓기 (A First Model Behind an API)

> 작은 모델을 학습해 저장한 다음 요청을 먼저 검사하고 답하는 인터페이스로 감쌉니다.

**유형:** 만들기   **선수 지식:** 기울기와 경사 하강법, 한꺼번에 계산하는 배열   **시간:** 약 20분

![첫 모델을 API로 내놓기 (A First Model Behind an API) 표지 그림](../assets/cover.jpg)

*AI로 만든 그림 (Z-Image Turbo)*

## 쉽게 말하면

노트북 속 모델은 다른 사람이 질문할 수 있어야 쓸모가 있어요. 식당 주문대를 떠올려 보세요. 손님이 주문서를 내면 주문대가 주문서가 제대로 채워졌는지 보고 주방이 요리해서 음식이 나와요.

제대로 채우지 않은 주문서는 무엇이 잘못인지 적어서 바로 돌려줘요. 주방까지 가지 않아요.

## 핵심 용어

- **Client and server**: client는 묻는 프로그램이고 server는 계속 켜져 있으면서 답하는 프로그램입니다.
- **Request**: client가 모델에 무언가를 물으려고 보내는 메시지입니다.
- **Response**: 되돌려 보내는 메시지로 답이나 오류가 들어 있습니다.
- **API**: 프로그램이 서비스에 요청을 보내고 응답을 받는 약속된 방식입니다.
- **Validation**: 받은 요청을 처리하기 전에 빠진 필드가 없고 형식과 범위가 맞는지 확인하는 일입니다.
- **Status code**: 응답에 담겨 일이 어떻게 되었는지 알려 주는 숫자입니다. 성공은 200이고 입력 문제는 422입니다.

## 문제

스팸 모델을 학습했습니다. 메일 앱이 이메일의 링크 수와 느낌표 수를 보내고 판정을 돌려받으려 합니다. 앱이 필드를 빠뜨리거나 숫자 자리에 글자를 보내면 어떻게 될까요?

## 개념

실제 모델에는 모르는 사람이 잘못된 입력을 보냅니다.

모델은 링크 수와 느낌표 수에 각각 가중치(weights)를 곱하고 세 번째 숫자를 더한 다음 0과 1 사이 값으로 바꿉니다. 그 값이 스팸 확률입니다. 0.5 이상이면 스팸으로 판정합니다. 학습은 연습용 메일 8개를 보고 이 세 숫자를 찾는 일입니다.
셋 다 0에서 시작하면 모든 메일이 0.5입니다. 이때 손실(loss), 즉 추측이 틀린 정도는 0.693입니다.

```text
링크 5개, 느낌표 1개
1.84 x 5 = 9.20
1.18 x 1 = 1.18
합: 9.20 + 1.18 - 6.11 = 4.27
0과 1 사이로: 0.986  -> spam

링크 0개, 느낌표 0개
합: 0 + 0 - 6.11 = -6.11
0과 1 사이로: 0.002  -> ok

합이 0이면 정확히 0.5가 됩니다
```

[![검사를 지나는 요청 셋 중 둘은 답을 받고 하나는 막히는 영상](../assets/clip.gif)](../assets/clip.mp4)

*초록은 200 응답입니다. 요청 1과 2는 입력 검사(check input)를 지나 모델에 닿습니다. 요청 3은 필드가 빠져서(missing field) 422를 받고 주황으로 바뀝니다.*

응답 예시입니다.

```text
links 5, exclaims 1  -> 200, 0.9863, spam
links 5              -> 422, missing field: exclaims
links "five"         -> 422, links must be a number
links true           -> 422, links must be a number
```

![요청 하나가 거치는 길](../assets/diagram-request-path.gif)

*잘못된 입력(invalid)은 검사(Check the input fields, 보라)에서 바로 422로 답하고(빨강) 모델(노랑)에는 닿지 않습니다.*

![한 번 학습하고 여러 번 쓰는 흐름](../assets/diagram-train-once.gif)

*학습이 끝나면(train, 보라) 가중치를 저장하고(save, 노랑) 서버가 시작할 때 한 번 불러옵니다(load, 초록).*

![학습 손실과 모델이 답하는 확률 곡선](../assets/fig-train-and-serve.gif)

*왼쪽 파랑: 학습으로 손실(loss)이 0.69에서 0.01로 내려갑니다. 오른쪽 주황: 링크(links)가 많을수록 스팸 확률(spam probability)이 올라가고 점선 0.5부터 스팸입니다.*

<details><summary>The math (optional)</summary>

모델은 p = σ(w·x + b)를 계산하고 σ(z) = 1 / (1 + e⁻ᶻ)입니다. 손실은 −[y ln p + (1 − y) ln(1 − p)]의 평균입니다.

- x: 두 개수. w: 각 개수의 가중치. b: 세 번째 숫자.
- σ: 값을 0과 1 사이로 바꾸는 함수. e: 약 2.718인 정해진 수.
- y: 정답이며 스팸이면 1. ln: 자연로그.

가중치가 0이면 모든 p가 0.5라서 처음 손실은 ln 2 = 0.693입니다.

</details>

## 만들기

`train`은 이 숫자들을 찾습니다. `save`와 `load`는 모델을 JSON(이름 붙은 값을 적는 글자 형식)으로 바꾸고 되돌립니다. `handle`은 API 전체를 담은 함수 하나입니다.

```python
def train(X, Y, lr: float = 0.5, steps: int = 500) -> dict:
    # 8 practice emails -> {"w": [1.84, 1.18], "b": -6.11}
    w, b = np.zeros(X.shape[1]), 0.0
    for _ in range(steps):
        gw, gb = grad(w, b, X, Y)
        w, b = w - lr * gw, b - lr * gb
    return {"w": w.tolist(), "b": b}

def save(model): return json.dumps(model)
def load(text): return json.loads(text)

def predict(model, x):  # [5, 1] -> 0.986; np.dot: multiply matching numbers, then add
    return float(sigmoid(np.dot(model["w"], x) + model["b"]))

# the checks inside parse(body): {"links": 5, "exclaims": 1} -> [5.0, 1.0]
for f in FIELDS:
    v = body.get(f)
    if v is None:
        raise ValueError(f"missing field: {f}")
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ValueError(f"{f} must be a number")
    if not math.isfinite(v) or v < 0:
        raise ValueError(f"{f} must be zero or more")
    out.append(float(v))

def handle(model, body):  # {"links": 5} -> 422, {"error": "missing field: exclaims"}
    try:
        x = parse(body)
    except ValueError as e:
        return 422, {"error": str(e)}
    p = predict(model, x)
    return 200, {"spam_probability": round(p, 4), "label": "spam" if p >= 0.5 else "ok"}
```

`true`도 거절합니다. Python이 1로 세어 버려 실수가 가려지기 때문입니다. 모델은 서버를 켤 때 한 번만 불러옵니다. 요청은 가중치를 읽기만 하니까요.

```bash
cd ai-engineering-roadmap-guide
python3 -m pytest phases/03-python-for-ai/03-a-first-model-behind-an-api -q
python3 phases/03-python-for-ai/03-a-first-model-behind-an-api/code/main.py
```

## 실제 도구로 보기

FastAPI는 만든 함수를 웹에서 부를 수 있게 해 주는 도구입니다. 이 레슨에서는 설치하지 않아도 됩니다.
`@app.post("/predict")`는 `/predict` 주소로 요청이 오면 `route`를 실행하라는 뜻입니다.

```python
@app.post("/predict")
def route(body: dict):
    status, out = handle(MODEL, body)
    return JSONResponse(out, status_code=status)
```

Sources: [FastAPI first steps](https://fastapi.tiangolo.com/tutorial/first-steps/),
[FastAPI testing](https://fastapi.tiangolo.com/tutorial/testing/).

## 결과물

`outputs/skill-model-api-checklist.md`는 모델 API의 입력 검사와 분명한 오류와 안전한 불러오기를 점검합니다.

## 연습 문제

1. 링크 2개와 느낌표 2개의 합을 손으로 구해 보세요. spam일까요, ok일까요?
2. `{"links": -1, "exclaims": 0}`으로 `parse`의 검사를 따라가 보세요. 무엇이 돌아올까요?
3. `code/main.py`에서 `steps: int = 500`을 `steps: int = 50`으로 바꾸세요. 링크 5개와 느낌표 1개의 응답은 어떻게 달라지나요?

<details><summary>정답</summary>

1. 3.68 + 2.36 - 6.11 = -0.07입니다. 0보다 조금 작아서 확률도 0.5보다 조금 작은 0.48이고 ok입니다.
2. 422와 함께 links must be zero or more가 돌아옵니다.
3. 0.9863에서 0.9423으로 내려갑니다. 여전히 spam이지만 덜 확신합니다.

사이트 미션: `parse`의 `out.append(float(v))` 바로 앞에 `if v > 100: raise ValueError(f"{f} must be at most 100")`를 더합니다. 그러면 응답이 422가 됩니다.

</details>
