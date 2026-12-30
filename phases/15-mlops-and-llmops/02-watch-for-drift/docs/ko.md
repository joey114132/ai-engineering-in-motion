# 드리프트 감시 (Watch for Drift)

> 실시간 입력을 학습 입력과 비교해서 답이 조용히 나빠지기 전에 경보를 냅니다.

**유형:** 만들기   **선수 지식:** 확률 기초와 API 뒤에 있는 모델   **시간:** 약 15분

![드리프트 감시 (Watch for Drift) 표지 그림](../assets/cover.jpg)

*AI로 만든 그림 (Z-Image Turbo)*

## 쉽게 말하면

요리사가 여름 토마토로 수프 맛을 맞췄어요. 겨울에는 토마토 맛이 달라지는데 요리사는 같은 레시피를 쓰니 그릇마다 맛이 어긋나요.

monitoring은 배달된 상자의 맛을 보고 여름 토마토와 비교하는 일이에요. 모델도 약점이 같아요. 입력이 학습 데이터에서 멀어지면 답이 어긋나는데 진짜 정답은 너무 늦게 와서 미리 알려 주지 못해요.

## 핵심 용어

- **Drift**: 모델이 받는 입력이 학습할 때 본 입력과 달라지는 변화입니다.
- **Reference data**: 실시간 요청을 비교할 기준이 되는 학습 시점의 표본입니다.
- **PSI**: 분포 하나가 다른 분포에서 얼마나 움직였는지 나타내는 점수입니다. 0이면 같고 클수록 멀리 떨어진 것입니다.
- **Alert threshold**: 이 점수를 넘으면 monitor가 경보를 울리는 기준선입니다.
- **Span**: "predict"처럼 요청의 한 단계를 재서 걸린 시간과 함께 남긴 기록입니다.

## 문제

모델은 하루 종일 요청을 받지만 아무도 모델이 받는 숫자를 확인하지 않습니다. 어느 주부터 센서가 값을 조금 높게 읽기 시작하고 그 차이가 점점 커집니다. 서비스는 멀쩡히 떠서 답을 내므로 오류가 한 번도 나지 않습니다.

## 개념

monitor는 "입력이 움직였다"를 창마다 숫자 하나로 바꿉니다. 창은 연달아 온 요청 300개 묶음입니다.

```text
학습:     낮은 값 절반, 높은 값 절반
실시간 1: 낮음 30%, 높음 70%
실시간 2: 낮음 20%, 높음 80%

PSI는 칸마다 (실시간 - 학습)
      x ln(실시간 / 학습)을 더한 값

실시간 1:  -0.2 x ln(0.3 / 0.5) = 0.102
           +0.2 x ln(0.7 / 0.5) = 0.067
           합 0.169, 0.2 아래: 조용함

실시간 2:  -0.3 x ln(0.2 / 0.5) = 0.275
           +0.3 x ln(0.8 / 0.5) = 0.141
           합 0.416, 0.2 위: 경보(ALERT)
```

[![실시간 히스토그램이 학습 히스토그램의 오른쪽으로 밀리고 PSI 막대가 선을 넘는 영상](../assets/clip.gif)](../assets/clip.mp4)

*회색 선은 학습 데이터이고 파란색은 실시간 데이터입니다. 아래의 PSI 막대는 점선을 넘으면 주황색이 됩니다. 창 6부터 넘습니다.*

![학습 데이터와 실시간 창이 PSI로 가고 경보로 이어지는 흐름](../assets/diagram-drift-flow.gif)

*실시간 창(Live window, 노란색)마다 같은 학습 데이터(Reference, 파란색)와 비교합니다. PSI(보라색)가 크면 경보(빨간색)가 울립니다.*

![요청이 빠른 입력 점검과 느린 정확도 점검으로 갈라지는 그림](../assets/diagram-input-first.gif)

*입력 점검(초록색)은 지금(now) 하고 정확도 점검(회색)은 정답이 온 나중에(later) 합니다.*

![창별 PSI 막대와 학습 대비 실시간 히스토그램](../assets/fig-psi-by-window.gif)

*주황색 막대는 창 6부터 울린 경보입니다. 오른쪽에서 검은 테두리는 학습 데이터(training data), 파란색은 창 0, 주황색은 창 11입니다.*

<details><summary>The math (optional)</summary>

레슨은 reference를 개수가 같은 10개 bin으로 나눕니다. bin마다 reference 비율을 `p`, 실시간 비율을 `q`라 하면 `PSI = sum((q - p) * ln(q / p))`입니다. 어느 항도 음수가 되지 않습니다.

창 5는 평균이 0.3 움직였고 PSI는 0.12입니다. 창 6은 0.6 움직였고 PSI가 0.47이라 문턱 0.2를 넘습니다.

</details>

## 만들기

PSI는 두 표본을 reference의 decile로 나눠 셉니다. 경계 밖의 값은 바깥 bin에 들어가고 하한값이 빈 bin 때문에 log가 깨지는 것을 막습니다.

```python
# ref: 50 zeros and 50 ones, live: 20 zeros and 80 ones
# psi(ref, live, bins=2) -> 0.416
def psi(ref, live, bins=10):
    s = sorted(ref)
    cuts = [s[len(s) * i // bins] for i in range(1, bins)]

    def shares(xs):
        counts = [0] * bins
        for x in xs:
            counts[bisect.bisect(cuts, x)] += 1
        return [max(c / len(xs), 1e-4) for c in counts]  # never exactly 0

    return sum((q - p) * math.log(q / p) for p, q in zip(shares(ref), shares(live)))
```

span은 한 단계의 시간을 재서 그 단계가 실패해도 기록합니다.

```python
# with span(log, "psi"): psi(ref, live)
# log -> [{"span": "psi", "ms": 0.6}]
@contextmanager
def span(log, name):
    t = time.perf_counter()
    try:
        yield
    finally:
        log.append({"span": name, "ms": (time.perf_counter() - t) * 1000})
```

```bash
cd ai-engineering-in-motion
python3 -m pytest phases/15-mlops-and-llmops/02-watch-for-drift -q
python3 phases/15-mlops-and-llmops/02-watch-for-drift/code/main.py
```

## 실제 도구로 보기

Evidently는 reference 표와 실시간 표로 drift 보고서를 만들고 OpenTelemetry는 운영 중에 span을 기록합니다.

Sources: [Evidently docs](https://docs.evidentlyai.com/), [OpenTelemetry docs](https://opentelemetry.io/docs/).

## 결과물

`outputs/skill-drift-watch-check.md`는 서비스에 빠진 입력 monitor와 alert threshold와 요청 시간 기록을 점검합니다.

## 연습 문제

1. 학습은 낮은 값과 높은 값이 절반씩이고 실시간은 낮음 10%, 높음 90%입니다. ln(0.2) = -1.609이고 ln(1.8) = 0.588일 때 PSI는 얼마입니까?
2. `code/main.py`에서 `step: float = 0.3`을 `step: float = 0.15`로 바꿔 이동폭을 절반으로 줄이세요. 어느 창이 가장 먼저 경보를 냅니까?
3. 이번에는 `step: float = 0`으로 바꾸고 `* step, 1)`을 `* step, 2)`로 바꾸세요. 평균은 그대로이고 퍼짐만 두 배가 됩니다. monitor가 알아챕니까?

<details><summary>정답</summary>

1. -0.4 x -1.609 + 0.4 x 0.588 = 0.644 + 0.235 = 0.879입니다.
2. PSI가 0.348인 창 8입니다. 창 7은 0.184에 그칩니다. 천천히 움직이면 늦게 잡힙니다.
3. 알아챕니다. 평균은 움직이지 않지만 모든 창이 PSI 0.42에서 0.66으로 경보를 냅니다. PSI는 평균이 아니라 모양을 비교합니다.

사이트 미션: PSI가 0.673인 창 7입니다. 창 6의 0.473은 이제 선 아래입니다. 기준선을 올리면 잘못 울리는 경보는 줄지만 알림이 늦어집니다.

</details>
