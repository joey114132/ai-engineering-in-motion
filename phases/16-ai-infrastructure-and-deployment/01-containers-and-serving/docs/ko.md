# 컨테이너와 서빙 (Containers and Serving)

> 응답이 빠른 모델도 부하에서는 뒤처지는 이유와 batching과 replica가 그것을 해결하는 방법을 봅니다.

**유형:** 만들기   **선수 지식:** API 뒤에 있는 모델과 Python 기초   **시간:** 약 15분

![컨테이너와 서빙 (Containers and Serving) 표지 그림](../assets/cover.jpg)

*AI로 만든 그림 (Z-Image Turbo)*

## 쉽게 말하면

바리스타는 한 번 만들 때마다 원두를 갈고 기계를 닦아야 해요. 몇 잔을 만들든 이 준비는 똑같아요. 한 잔씩 만들면 손님이 그 준비보다 빨리 올 때마다 줄이 길어져요.

몇 초 기다렸다가 여러 잔을 한꺼번에 만들면 준비를 같이 쓰니 줄이 짧게 유지돼요. 바리스타를 한 명 더 두면 나란히 일해서 줄을 줄여요. 모델 서버에도 똑같은 두 가지 방법이 있어요.

## 핵심 용어

- **Container**: 필요한 것을 모두 담아 포장한 프로그램으로 기계 안의 다른 프로그램과 분리되어 돌아갑니다.
- **Replica**: 같은 container image로 시작한 서비스의 실행 중인 복사본 하나입니다.
- **Batching**: 요청 여러 개를 모델 호출 한 번으로 처리하는 것입니다.
- **Latency**: 요청을 보내고 답을 받을 때까지 걸리는 시간입니다.
- **Readiness check**: 모델을 다 불러오기 전에는 복사본에 트래픽을 보내지 않게 하는 검사입니다.

## 문제

모델은 요청 하나에 25 ms가 걸려서 초당 40개를 처리할 거라 기대합니다. 초당 60개가 오면 뒤에 선 줄이 끝없이 길어집니다. 모델은 느려지지 않았는데 사용자는 답을 몇 초씩 기다립니다.

## 개념

서빙은 줄 서기이고 batching이나 replica를 늘리면 줄이 길어지지 않습니다.

```text
모델 호출 한 번: 준비 20 ms + 요청마다 5 ms

호출당 요청      시간    초당 처리하는 수
1개              25 ms   1000 / 25 = 40
2개              30 ms   2000 / 30 = 66.7
8개              60 ms   8000 / 60 = 133
복사본 2, 1개씩  25 ms   2 x 40    = 80

요청은 초당 60개 도착
한 건씩: 60 - 40 = 매초 20개씩 줄이 늚
10초 뒤: 20 x 10 = 200개가 줄에 있음
마지막 요청은 200 x 25 ms = 5초를 기다림
(시뮬레이션에서는 4.8초)
```

[![한 건씩 처리의 지연만 오르고 batching과 replica 둘은 낮게 머무는 영상](../assets/clip.gif)](../assets/clip.mp4)

*한 건씩 처리(one by one, 주황색)만 계속 오릅니다. 8개씩 묶기(batch of 8, 파란색)와 replica 둘(two replicas, 초록색)은 낮게 머뭅니다. 세로축은 가장 최근 요청의 지연(latency)입니다.*

![image가 container가 되고 ready 검사를 통과한 뒤 트래픽을 받는 흐름](../assets/diagram-image-to-traffic.gif)

*image(파란색)에서 container(보라색)를 시작합니다. 준비 확인(Ready?, 노란색)을 통과해야 트래픽(초록색)을 받습니다.*

![요청이 한 batch로 묶여 모델 호출 하나를 같이 쓰는 그림](../assets/diagram-batching.gif)

*기다리는 요청(노란색)이 batch(보라색)로 묶여 호출 한 번(파란색)을 같이 쓰고 각자 답(초록색)을 받습니다. batch는 가득 차거나 10 ms가 지나면 닫힙니다.*

![세 설정의 시간별 지연과 batch 크기별 처리 요청 수](../assets/fig-latency-and-throughput.gif)

*왼쪽은 영상과 색이 같고 세로축이 log scale입니다. 오른쪽에서 호출당 요청이 2개만 돼도 초당 도착하는 60개(점선)를 넘습니다.*

<details><summary>The math (optional)</summary>

요청 `n`개를 담은 호출은 `20 + 5n` ms가 들고 초당 `1000n / (20 + 5n)`개를 처리합니다.

p95는 요청의 95%가 그 안에 끝나는 지연입니다. p95는 한 건씩 4486 ms, batching 72 ms, replica 둘 78 ms입니다.

</details>

## 만들기

서버는 가장 오래 기다린 요청을 잡은 뒤 batch가 가득 차거나 `max_wait` ms가 지날 때까지 기다립니다. 일은 가장 먼저 비는 replica로 가고 아직 불러오는 중인 replica는 빈 것으로 치지 않습니다.

```python
SETUP, PER_ITEM = 20.0, 5.0

# cost(1) -> 25.0 ms, cost(8) -> 60.0 ms
def cost(n):
    return SETUP + PER_ITEM * n

# arrivals at 0, 2, 4 and 100 ms, batch of up to 8, wait up to 10 ms
# simulate([0, 2, 4, 100], 8, 10) -> ([45.0, 43.0, 41.0, 35.0], [3, 1])
def simulate(a, max_batch, max_wait, replicas=1, ready_at=None):
    free = list(ready_at) if ready_at else [0.0] * replicas
    lat, sizes, i = [0.0] * len(a), [], 0
    while i < len(a):
        r = min(range(len(free)), key=free.__getitem__)
        t0 = max(free[r], a[i])            # a replica is free and a request waits
        full = a[i + max_batch - 1] if i + max_batch <= len(a) else math.inf
        close = max(t0, min(full, a[i] + max_wait))
        j = i
        while j < len(a) and j - i < max_batch and a[j] <= close:
            j += 1
        done = close + cost(j - i)         # the whole batch finishes together
        for k in range(i, j):
            lat[k] = done - a[k]
        free[r] = done
        sizes.append(j - i)
        i = j
    return lat, sizes
```

```bash
cd ai-engineering-in-motion
python3 -m pytest phases/16-ai-infrastructure-and-deployment/01-containers-and-serving -q
python3 phases/16-ai-infrastructure-and-deployment/01-containers-and-serving/code/main.py
```

## 실제 도구로 보기

Docker가 image를 만들고 Kubernetes가 replica를 계속 띄워 두면서 readiness probe가 통과할 때까지 트래픽을 막습니다. Triton의 dynamic batcher는 `max_batch`처럼 요청을 묶습니다.

Sources: [Docker get started](https://docs.docker.com/get-started/),
[Kubernetes probes](https://kubernetes.io/docs/tasks/configure-pod-container/configure-liveness-readiness-startup-probes/),
[Triton model configuration](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/model_configuration.html).

## 결과물

`outputs/skill-serving-check.md`는 모델 서비스의 batching과 replica 수와 readiness 설정을 점검합니다.

## 연습 문제

1. 4개씩 묶으면 초당 몇 개를 처리합니까? 초당 90개가 와도 따라갑니까?
2. `code/main.py`에서 `max_batch=8, max_wait=10`을 `max_batch=8, max_wait=0`으로 바꾸세요. 평균 batch 크기가 1로 떨어집니까?
3. `replicas=2)`를 `replicas=2, ready_at=[0.0, 3000.0])`로 바꿔 복사본 하나가 3초 동안 모델을 불러오게 하세요. replica 둘의 p95는 어떻게 됩니까?

<details><summary>정답</summary>

1. 4000 / (20 + 5 x 4) = 초당 100개이므로 따라갑니다.
2. 아닙니다. 2.1에서 1.9로 조금 줄 뿐입니다. 서버가 일하는 동안 요청이 쌓여서 그래도 함께 나갑니다.
3. 78 ms에서 656 ms로 오릅니다. 3초 동안은 초당 60개가 오는데 복사본 하나가 혼자 40개씩 처리합니다.

사이트 미션: 8개씩 묶기만 p95 101 ms로 따라갑니다. 한 건씩은 40개, replica 둘은 80개라 둘 다 100개보다 적어서 줄이 길어집니다.

</details>
