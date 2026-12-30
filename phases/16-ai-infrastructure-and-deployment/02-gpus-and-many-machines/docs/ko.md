# GPU와 여러 기계 (GPUs and Many Machines)

> 학습 batch 하나를 여러 worker에 나누고 답이 달라지지 않는 것을 확인한 뒤 worker를 늘려도 이득이 줄어드는 이유를 봅니다.

**유형:** 만들기   **선수 지식:** gradient descent와 GPU라는 개념   **시간:** 약 20분

![GPU와 여러 기계 (GPUs and Many Machines) 표지 그림](../assets/cover.jpg)

*AI로 만든 그림 (Z-Image Turbo)*

## 쉽게 말하면

친구들과 산더미 같은 우편물을 분류한다고 해 봐요. 더미를 나눠 주고 각자 자기 몫을 센 다음 모두가 합계를 맞춰 보면 돼요.

더미를 나누면 세는 일이 빨라져요. 합계를 맞추는 시간은 친구가 늘어도 줄지 않아요. 그래서 친구가 한 명 늘 때마다 도움은 조금씩 작아져요.

## 핵심 용어

- **Shard**: GPU 하나가 맡는 batch의 한 조각입니다.
- **Data parallelism**: 모든 GPU가 모델 전체를 갖고 각자의 shard로 학습하는 방식입니다.
- **All-reduce**: 모든 GPU가 모든 gradient의 평균을 갖게 되는 단계입니다.
- **Speedup**: 한 단계가 GPU 하나일 때보다 몇 배 빠른지를 나타냅니다.

## 문제

GPU 하나로 한 단계에 128 ms가 걸립니다. GPU를 늘리면 16배 빨라질 거라 기대합니다. 그런데 GPU가 늘수록 서로 말을 주고받는 시간이 커져서 16개로도 2.8배만 빨라집니다.

## 개념

data parallelism은 무엇을 배우는지는 그대로 두고 속도만 바꿉니다.

```text
예시 256개 x 0.5 ms = GPU 1개로 128 ms
GPU k개가 gradient를 나누는 시간(통신):
2 x (k - 1) / k x 20 ms

4개:   계산  128 / 4        = 32 ms
       통신  2 x 3/4 x 20   = 30 ms
       합 62 ms, 128 / 62 = 2.06배 빠름
16개:  계산  128 / 16       = 8 ms
       통신  2 x 15/16 x 20 = 37.5 ms
       합 45.5 ms, 128 / 45.5 = 2.81배

shard 두 개를 행 수로 가중해 평균
3행의 gradient는 2, 1행의 gradient는 6
(3 x 2 + 1 x 6) / 4 = 3
(2 + 6) / 2 = 4로 계산하면 틀림
```

[![worker 하나와 넷의 직선이 학습 내내 겹치는 영상](../assets/clip.gif)](../assets/clip.mp4)

*점의 색 하나가 worker 하나의 shard입니다. 회색 선(1 worker)과 검은 선(4 workers)이 계속 겹칩니다. 화면의 lines differ by는 두 선의 차이입니다.*

![batch를 나눠 주고 gradient를 평균 내서 모든 GPU가 같은 걸음을 내딛는 그림](../assets/diagram-parallel-step.gif)

*shard(노란색)를 GPU(파란색)에 나눠 주고 gradient를 평균 낸(보라색) 다음 모두 같은 걸음을 내딛습니다(초록색).*

![GPU가 늘면 계산 시간은 줄고 통신 시간은 그대로인 그림](../assets/diagram-compute-vs-comms.gif)

*GPU가 1개(파란색), 4개(노란색), 16개(빨간색)로 늘면 계산(compute)은 줄지만 통신(communicate)은 줄지 않습니다.*

![단계 시간의 계산과 통신 몫, GPU 수에 따른 speedup](../assets/fig-speedup.gif)

*왼쪽은 계산(compute, 파란색)과 통신(communicate, 주황색)입니다. 오른쪽은 실제 speedup(this model, 파란색)과 이상적인 speedup(ideal, 점선)입니다.*

<details><summary>The math (optional)</summary>

ring 방식 all-reduce는 `2(k−1)/k × 20` ms가 드는데 NCCL 문서도 같은 꼴을 씁니다. `k`가 커지면 40 ms에 가까워지므로 GPU를 얼마를 더해도 speedup은 `128 / 40 = 3.2`를 넘지 못합니다. 효율(efficiency)은 speedup을 `k`로 나눈 값입니다.

</details>

## 만들기

worker마다 자기 shard의 gradient를 구합니다. 평균은 shard 크기로 가중하므로 batch 하나로 계산한 답과 같습니다.

```python
# shard([1, 2, 3, 4, 5], 2) -> [[1, 3, 5], [2, 4]]
def shard(rows, k):
    return [rows[i::k] for i in range(k)]

# the gradient [dw, db] of one worker's rows
# grad(0, 0, [(1, 3), (2, 5)]) -> [-13.0, -8.0]
def grad(w, b, rows):
    err = [(w * x + b - y, x) for x, y in rows]
    return [2 * sum(e * x for e, x in err) / len(rows), 2 * sum(e for e, _ in err) / len(rows)]

# allreduce([[2, 0], [6, 0]], [3, 1]) -> [3.0, 0.0]
def allreduce(grads, sizes):
    total = sum(sizes)
    return [sum(g[i] * n for g, n in zip(grads, sizes)) / total for i in range(2)]
```

테스트는 worker 하나와 넷이 단계마다 같은 loss를 내는지 확인합니다.

```bash
cd ai-engineering-in-motion
python3 -m pytest phases/16-ai-infrastructure-and-deployment/02-gpus-and-many-machines -q
python3 phases/16-ai-infrastructure-and-deployment/02-gpus-and-many-machines/code/main.py
```

## 실제 도구로 보기

PyTorch의 DistributedDataParallel이 이 반복을 실제 GPU에서 돌립니다. Ray는 Python 함수를 task로 만들어 여러 기계에서 실행하고 Kubernetes는 GPU를 배정합니다.

Sources: [PyTorch DDP tutorial](https://pytorch.org/tutorials/beginner/ddp_series_intro.html),
[NCCL performance notes](https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md),
[Ray Core walkthrough](https://docs.ray.io/en/latest/ray-core/walkthrough.html).

## 결과물

`outputs/skill-scaling-check.md`는 여러 GPU 계획의 예상 speedup과 통신 비중을 점검합니다.

## 연습 문제

1. GPU 8개로 한 단계에 몇 ms가 걸리고 speedup은 얼마입니까?
2. 한 shard는 240행이고 gradient가 1, 다른 shard는 16행이고 gradient가 9입니다. 가중 평균과 단순 평균은 각각 얼마입니까?
3. `code/main.py`에서 `= 256, 0.5`를 `= 1024, 0.5`로 바꾸세요. 이제 GPU 16개의 speedup은 얼마입니까?

<details><summary>정답</summary>

1. 128 / 8 + 2 x 7/8 x 20 = 16 + 35 = 51 ms입니다. speedup은 128 / 51 = 2.51입니다.
2. 가중 평균은 (240 x 1 + 16 x 9) / 256 = 1.5입니다. 단순 평균은 (1 + 9) / 2 = 5로 16행짜리를 너무 크게 칩니다.
3. 2.81에서 7.37로 오릅니다. 단계당 계산은 4배로 늘지만 통신은 그대로 37.5 ms라서 통신이 차지하는 몫이 작아집니다.

사이트 미션: 65%입니다. 통신이 35 ms에서 8.75 ms로 줄어서 한 단계가 24.8 ms, speedup이 5.17이 됩니다.

</details>
