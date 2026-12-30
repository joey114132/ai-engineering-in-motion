# 모델을 REST 뒤에 두기 (A Model Behind REST)

> 모델을 작은 웹 API로 감싸고 실수마다 어떤 status code를 받는지 배웁니다.

**유형:** 만들기   **선수 지식:** 첫 모델을 API로 내놓기   **시간:** 약 15분

![모델을 REST 뒤에 두기 (A Model Behind REST) 표지 그림](../assets/cover.jpg)

*AI로 만든 그림 (Z-Image Turbo)*

## 쉽게 말하면

식당에는 메뉴와 웨이터와 주방이 있어요. 손님은 주방에 들어가지 않아요. 이름으로 주문하면 웨이터가 음식을 가져오거나 안 되는 이유를 말해 줘요.

웹 API는 모델의 웨이터예요. 요청은 무엇을 어떻게 원하는지 말해요. 답은 결과를 담고 있거나 무엇이 틀렸는지 알려 줘서 호출한 쪽이 고칠 수 있어요.

## 핵심 용어

- **Endpoint**: 주소와 method를 합친 것으로 핸들러 하나가 답하며 예를 들면 예측 만들기입니다.
- **Request**: 호출한 쪽이 보내는 메시지이고 method와 경로와 가끔 본문으로 이루어집니다.
- **Status code**: 답에 들어 있는 세 자리 숫자입니다. 요청이 성공했는지 누가 고쳐야 하는지를 알려 줍니다.
- **JSON**: 이름 붙은 값을 담는 평범한 텍스트이고 대부분의 요청과 답의 본문에 쓰입니다.
- **Validation**: 모델을 돌리기 전에 본문의 모양이 맞는지 확인하는 일입니다.

## 문제

주피터 노트북 파일 안에만 있는 모델은 폰 앱이 쓸 수 없습니다. 앱에는 변하지 않는 주소 하나와 문제가 있을 때 분명한 답이 필요합니다. 실수마다 답은 어떤 모양이어야 할까요?

## 개념

실제 AI 제품은 API를 거쳐 모델에 닿으므로 status code는 모든 client가 무엇이 틀렸는지 아는 방법입니다.

```text
확인은 이 순서로 합니다

요청                         막힌 곳     code
GET /models                  경로        404
DELETE /health               method      405
POST /predictions, not json  JSON        400
POST /predictions, {}        text 필드   422
POST /predictions, {"text":
  "fast and great"}          없음        201

그다음 장난감 모델이 점수를 매깁니다
(긍정 낱말 수 - 부정 낱말 수) / 낱말 수
fast, great / 낱말 3개: (2 - 0) / 3 = 0.667
0보다 크므로 positive(긍정)
```

[![요청 아홉 개가 하나씩 들어와 status code를 받는 영상](../assets/clip.gif)](../assets/clip.mp4)

*초록색 code는 성공(ok)이고 주황색 code는 호출한 쪽이 고쳐야 한다는 뜻(fix)입니다.*

![요청 하나가 router와 handler를 지나는 흐름](../assets/diagram-request.gif)

*요청(파란색)이 router(보라색)에 닿으면 handler(노란색)가 확인하고 답합니다(초록색).*

![status code를 정하는 확인 순서](../assets/diagram-codes.gif)

*경로(Path), method, 본문(Body) 순서로 봅니다. 아니요(no)는 빨간색 code로 끝나고 세 번 다 예(yes)여야 초록색에 닿습니다.*

![시험 요청 아홉 개가 받은 status code](../assets/fig-status-counts.gif)

*시험 요청 아홉 개 중 네 개는 성공했고(초록색) 다섯 개는 아닙니다(주황색).*

<details><summary>The math (optional)</summary>

status code는 첫 자리로 묶입니다. 2xx는 성공이고 4xx는 호출한 쪽이 요청을 바꿔야 한다는 뜻입니다.
시험 요청 아홉 개는 200이 둘, 201이 둘, 400이 하나, 404가 둘, 405가 하나, 422가 하나입니다.

</details>

## 만들기

`handle`은 method와 경로와 본문을 받아 status와 답을 돌려주는 평범한 함수입니다. 시험에 network가 필요 없습니다.

```python
# inside class Api
# handle("GET", "/health") -> 200, {"status": "ok"}
# handle("DELETE", "/health") -> 405, {"error": ..., "allow": "GET"}
def handle(self, method, path, body=b""):
    parts = path.strip("/").split("/")  # "/predictions/1" -> ["predictions", "1"]
    if parts == ["health"]:
        return self._only(method, "GET", lambda: (200, {"status": "ok"}))
    if parts == ["predictions"]:
        return self._only(method, "POST", lambda: self._create(body))
    if len(parts) == 2 and parts[0] == "predictions":
        return self._only(method, "GET", lambda: self._read(parts[1]))
    return 404, {"error": "no such path"}

# runs the action only if the method is the allowed one
@staticmethod
def _only(method, allowed, run):
    return run() if method == allowed else (405, {"error": "method not allowed", "allow": allowed})
```

JSON이 아닌 본문은 400을 받습니다. JSON이지만 모양이 틀리면 422를 받습니다. `make_server`는 같은 `Api`를 `http.server`로 실제 socket 뒤에 둡니다.

```bash
cd ai-engineering-in-motion
python3 -m pytest phases/14-ai-backend-and-api-development/01-a-model-behind-rest -q
python3 phases/14-ai-backend-and-api-development/01-a-model-behind-rest/code/main.py
```

## 실제 도구로 보기

FastAPI는 함수에 decorator를 붙여 endpoint를 선언하고 type hint로 본문을 확인합니다. Flask는 route decorator로 URL을 함수에 연결합니다. 둘 다 `handle`이 손으로 하는 routing과 parsing과 status code를 대신 해 줍니다.

Sources: [FastAPI tutorial](https://fastapi.tiangolo.com/tutorial/),
[Flask quickstart](https://flask.palletsprojects.com/en/stable/quickstart/),
[MDN HTTP methods](https://developer.mozilla.org/en-US/docs/Web/HTTP/Reference/Methods),
[MDN 422 status](https://developer.mozilla.org/en-US/docs/Web/HTTP/Reference/Status/422).

## 결과물

`outputs/skill-design-a-model-endpoint.md`는 코드를 쓰기 전에 endpoint와 본문과 status code를 적어 줍니다.

## 연습 문제

1. "good but slow and broken"에는 긍정 낱말이 하나, 부정 낱말이 둘 있습니다. 점수와 라벨은 무엇입니까?
2. `/predictions/` 경로는 POST만 받습니다. `GET /predictions/`는 어떤 code를 받습니까?
3. `code/main.py`에서 `b"not json"`을 `b'"hello"'`로 바꾸세요. 유효한 JSON이지만 문자열 하나뿐입니다. 어떤 code가 돌아옵니까?

<details><summary>정답</summary>

1. (1 - 2) / 5 = -0.2이므로 negative(부정)입니다.
2. 405이고 답에 허용되는 method인 POST가 적혀 있습니다.
3. 400이 아니라 422입니다. JSON은 읽을 수 있지만 `text` 필드가 없어서 모양이 틀립니다.

사이트 미션: allow가 GET인 405입니다. `/predictions/1`은 있는 경로지만 GET만 받습니다. DELETE를 받으려면 `handle`에 더하고 없는 id에는 404를 돌려주면 됩니다. 이때는 새 id를 따로 세어야 합니다. `len(self.items) + 1`은 아직 남아 있는 번호를 다시 쓸 수 있기 때문입니다.

</details>
