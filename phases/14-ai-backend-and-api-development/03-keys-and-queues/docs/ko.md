# 키와 큐 (Keys and Queues)

> 알맞은 호출자만 들이고 작업자가 죽어도 느린 작업이 사라지지 않게 지킵니다.

**유형:** 만들기   **선수 지식:** 토큰 스트리밍   **시간:** 약 15분

![키와 큐 (Keys and Queues) 표지 그림](../assets/cover.jpg)

*AI로 만든 그림 (Z-Image Turbo)*

## 쉽게 말하면

호텔은 손님마다 카드키를 줘요. 프런트는 카드의 사본을 두지 않고 카드가 진짜인지 확인할 방법만 갖고 있어요. 내 방 카드로는 직원 출입문이 열리지 않아요.

느린 일은 주방 주문서와 같아요. 웨이터는 주문서를 쓰고 테이블로 돌아가요. 게시판에 꽂아 둔 주문서는 요리사가 자리를 떠나도 남아요.

## 핵심 용어

- **Hash**: 글을 고정된 길이로 줄인 지문이고 거꾸로 글로 되돌릴 수 없습니다.
- **API key**: 호출자가 자신을 증명하려고 보내는 길고 무작위인 비밀 문자열입니다. 서버는 그 hash만 보관합니다.
- **Background job**: 저장해 두었다가 응답 뒤에 처리하는 느린 일이라서 호출자가 기다리지 않습니다.
- **Lease**: 한 작업자가 작업을 소유하는 시간 제한입니다. 시간이 지나면 작업은 다시 풀립니다.
- **Retry**: 실패한 작업을 다시 돌리는 것이고 허용되는 횟수에 한도가 있습니다.

## 문제

열려 있는 endpoint는 누구나 모델 예산을 쓰게 합니다. 또 1분 걸리는 요청은 연결을 붙들고 있을 수 없습니다. 호출자는 어디서 확인하고 느린 일은 어디서 기다려야 작업자가 죽어도 사라지지 않을까요?

## 개념

실제 AI API는 요청마다 key를 확인하고 느린 일을 큐에 넣으므로 나쁜 호출자 한 명이나 죽은 작업자 한 대가 전체를 무너뜨리지 못합니다.

```text
작업 6개, 작업자가 3번을 쥔 채 죽음

메모리 큐: 1, 2번은 끝나고 3~6번은 사라짐
데이터베이스 큐, lease 5초:
시각   일어난 일
 0초   1번과 2번 끝남
 0초   3번을 가져감, 시도 1, lease는 5초까지
       작업자가 죽음
10초   10은 5를 지났으므로 3번이 다시 풀림
10초   3번을 가져감, 시도 2, 끝남
10초   4, 5, 6번 끝남: 6개 중 6개

읽기만 되는 key를 확인할 때
key 없음   GET    401  누구인지 모름
맞는 key   GET    200
맞는 key   POST   403  허락되지 않음
```

[![작업자가 3번 작업을 쥔 채 죽고 데이터베이스 큐가 다시 해서 여섯 개를 모두 끝내는 영상](../assets/clip.gif)](../assets/clip.mp4)

*초록색은 끝난 작업, 노란색은 작업자가 쥔 작업, 주황색은 잃은 작업, 회색은 기다리는 작업입니다. 위는 메모리 큐(queue in memory), 아래는 데이터베이스 큐입니다.*

![401과 403과 200을 가르는 확인 순서](../assets/diagram-keys.gif)

*아니요(no)마다 빨간색 code로 끝나고 두 번 다 예(yes)여야 초록색에 닿습니다. 먼저 아는 key인지, 다음에 그 범위(scope)로 되는 일인지 봅니다.*

![요청이 작업을 저장하고 곧바로 답하는 흐름](../assets/diagram-queue.gif)

*답(초록색)은 바로 나갑니다. 작업은 데이터베이스(보라색)에서 작업자(노란색)를 기다립니다.*

![작업자가 죽은 뒤 끝낸 작업과 잃은 작업](../assets/fig-crash-survival.gif)

*초록색은 끝난 작업(finished), 주황색은 잃은 작업(lost)입니다.*

<details><summary>The math (optional)</summary>

SHA-256 hash는 256비트이고 16진수 64글자로 적으므로 저장된 key는 모두 같은 길이로 보입니다. hash에서 key를 알아내려면 맞는 것이 나올 때까지 key를 하나씩 넣어 봐야 합니다.

</details>

## 만들기

hash는 `hmac.compare_digest`로 비교합니다. 이 함수는 문자열이 어디서 달라도 같은 시간이 걸립니다.

```python
SCOPES = {"read": {"GET"}, "write": {"GET", "POST"}}

# store holds hashes, never keys: {hash_key(key): "read"}
# authorize(store, "GET", None) -> 401   (store, "POST", key) -> 403
def authorize(store, method, key):
    h = hash_key(key or "")
    scope = next((s for k, s in store.items() if key and hmac.compare_digest(k, h)), None)
    return 401 if scope is None else 200 if method in SCOPES[scope] else 403

# claim(c, now=0) -> (3, "job 3", 1)   claim(c, now=10) -> (3, "job 3", 2)
def claim(c, now, lease=5.0):
    row = c.execute("SELECT id, payload, tries FROM jobs WHERE state='queued' OR (state='running' AND lease<=?) ORDER BY id LIMIT 1", (now,)).fetchone()
    if row is None:
        return None                       # nothing to do
    if row[2] >= MAX_TRIES:               # tried too often: give up on this one
        _do(c, "UPDATE jobs SET state='dead' WHERE id=?", row[0])
        return claim(c, now, lease)
    _do(c, "UPDATE jobs SET state='running', lease=?, tries=tries+1 WHERE id=?", now + lease, row[0])
    return row[0], row[1], row[2] + 1
```

작업은 만료 시각과 함께 queued에서 running으로 넘어갑니다. 그 뒤의 `claim`은 그 시각이 지나야 running 작업을 가져갈 수 있습니다.

```bash
cd ai-engineering-in-motion
python3 -m pytest phases/14-ai-backend-and-api-development/03-keys-and-queues -q
python3 phases/14-ai-backend-and-api-development/03-keys-and-queues/code/main.py
```

## 실제 도구로 보기

FastAPI에는 보안 안내서와 응답을 보낸 뒤 일을 돌리는 `BackgroundTasks` 기능이 있습니다. Celery는 프로세스 하나보다 오래 살아야 하는 일을 위한 분산 task queue입니다.

Sources: [FastAPI security](https://fastapi.tiangolo.com/tutorial/security/),
[FastAPI background tasks](https://fastapi.tiangolo.com/tutorial/background-tasks/),
[Celery documentation](https://docs.celeryq.dev/en/stable/).

## 결과물

`outputs/skill-secure-an-ai-api.md`는 key 보관과 status code와 큐의 생존을 점검합니다.

## 연습 문제

1. 작업 8개가 기다리고 작업자가 6번을 쥔 채 죽습니다. 두 큐는 각각 몇 개를 끝냅니까?
2. `code/main.py`에서 `MAX_TRIES = 3`을 `MAX_TRIES = 1`로 바꾸세요. 3번 작업은 어떻게 됩니까?
3. `{hash_key(key): "read"}`를 `{hash_key(key): "write"}`로 바꾸세요. 출력되는 code 중 무엇이 바뀝니까?

<details><summary>정답</summary>

1. 메모리 큐는 5개를 끝내고 3개를 잃습니다. 데이터베이스 큐는 8개를 모두 끝내고 6번은 두 번째 시도에서 끝납니다.
2. dead로 표시되어 `{'dead': 1, 'done': 5}`가 나옵니다. 한 번뿐인 시도가 crash로 끝났습니다.
3. 마지막 것입니다. POST가 403이 아니라 200이 됩니다. 앞의 글자는 그대로 "read key"입니다.

사이트 미션: 1번부터 4번까지 끝났으므로 4개입니다. 데이터베이스 큐는 그래도 6개를 모두 끝내고 5번에 시도 2번을 씁니다.

</details>
