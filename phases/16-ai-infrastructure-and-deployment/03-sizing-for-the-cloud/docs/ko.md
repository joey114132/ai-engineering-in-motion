# 클라우드 용량 잡기 (Sizing for the Cloud)

> 하루 동안 변하는 트래픽에 기계를 몇 대 빌릴지 정하고 사는 방식마다 비용과 놓친 요청이 얼마인지 봅니다.

**유형:** 만들기   **선수 지식:** API 뒤에 있는 모델과 서버라는 개념   **시간:** 약 15분

![클라우드 용량 잡기 (Sizing for the Cloud) 표지 그림](../assets/cover.jpg)

*AI로 만든 그림 (Z-Image Turbo)*

## 쉽게 말하면

피자 가게는 점심에 한밤보다 오븐이 더 필요해요. 오븐을 한 해 동안 빌리면 시간당 값은 싸지만 놀 때도 값을 내요. 시간 단위로 빌리면 시간당 값은 비싸지만 쓸 때만 내요.

쉬지 않는 오븐은 길게 빌리고 붐비는 시간의 오븐은 그때그때 빌리는 것이 알맞은 조합이에요.

## 핵심 용어

- **Instance**: 요청을 처리하려고 빌린 가상 기계 한 대입니다.
- **On demand**: instance가 도는 동안만 시간 단위로 값을 내는 방식입니다.
- **Reserved**: 하루 24시간 값을 내기로 하고 시간당 가격을 낮춘 방식입니다.
- **Autoscaling**: 부하가 변하면 instance를 켜고 끄는 일입니다.
- **Headroom**: 측정한 부하보다 더 얹어 두는 여유 용량입니다.

## 문제

트래픽은 밤에 초당 100개이고 낮 12시에 500개이며 instance 하나가 50개를 처리합니다. 낮 12시에 맞추면 밤새 돈이 낭비되고 평균에 맞추면 낮 12시 요청의 절반을 놓칩니다.

## 개념

부하를 따라가고 사라지지 않는 부분만 reserved로 잡습니다.

```text
instance 하나가 초당 요청 50개를 처리
대수 = 지난 시간의 부하 x 1.2 / 50, 올림

시각  부하  대수                용량  놓침
6시   100   100 x 1.2 / 50 = 3  150   0
7시   204   100 x 1.2 / 50 = 3  150   54
8시   300   204 x 1.2 / 50 = 5  250   50
9시   383   300 x 1.2 / 50 = 8  400   0

하루 비용
늘 10대:       10 x 24 x 1.0      = 240
평균 5대:      5 x 24 x 1.0       = 120
부하 따라가기: 143시간 x 1.0      = 143
2대 reserved:  2 x 24 x 0.6       = 28.8
               + (143 - 48) x 1.0 = 95
               합                 = 123.8
```

[![용량이 요청량 곡선을 한 시간 늦게 따라가고 피크 기준 용량은 평평한 영상](../assets/clip.gif)](../assets/clip.mp4)

*검은 선은 부하(demand), 파란 선은 한 시간 늦게 따라가는 용량(autoscale)입니다. 주황색으로 칠한 곳은 놓친 요청이고 점선은 피크에 맞춘 용량(fixed at peak)입니다.*

![autoscaler가 지난 시간의 부하를 읽고 headroom을 더해 instance 수를 정하는 그림](../assets/diagram-autoscaler.gif)

*지난 시간의 부하(노란색)에 headroom(보라색)을 더해 대수(파란색)를 정하므로 부하가 빨리 오르면 놓치는 요청이 생깁니다.*

![on-demand instance가 피크를 맡고 reserved instance가 항상 켜진 기본분을 맡는 그림](../assets/diagram-reserved-plus-burst.gif)

*하루의 60퍼센트가 넘게 바쁜 것은 Reserved(초록색)로 잡고 나머지는 시간 단위(On demand, 노란색)로 빌립니다.*

![전략별 비용과 놓친 요청, reserved가 on demand를 이기는 지점을 보여 주는 그림](../assets/fig-cost-and-breakeven.gif)

*왼쪽에서 평균에 맞추면(fixed at average, 회색) 싸지만 27.2퍼센트를 놓칩니다(dropped). 오른쪽에서 바쁜 시간이 60퍼센트를 넘으면 reserved(초록색)가 더 쌉니다.*

<details><summary>The math (optional)</summary>

장난감 가격은 on demand가 시간당 1.0이고 reserved가 0.6입니다. reserved가 시간 단위 요금을 이기는 조건은 `24 × 0.6 < 24 × u`이고 사용 비율 `u`가 `0.6`을 넘는다는 뜻입니다.

</details>

## 만들기

scaler는 지난 시간의 부하에 headroom 20퍼센트를 얹어 이번 시간을 정합니다. reserved instance는 하루 종일 낮은 가격으로 돕니다.

```python
CAP = 50
ON_DEMAND, RESERVED = 1.0, 0.6

# need(100, 1.2) -> 3, need(300, 1.2) -> 8
def need(rps, headroom=1.0):
    return math.ceil(rps * headroom / CAP)

# d is the load in each of the 24 hours, counts the instances running
def run(d, counts, reserved=0):
    cost = reserved * 24 * RESERVED + sum(max(0, n - reserved) * ON_DEMAND for n in counts)
    dropped = sum(max(0, x - n * CAP) for x, n in zip(d, counts))
    return {"cost": cost, "dropped": dropped, "share": dropped / sum(d)}

# autoscale(demand())["cost"] -> 143.0, with reserved=2 -> 123.8
def autoscale(d, headroom=1.2, reserved=0):
    counts = [max(reserved, need(d[h - 1], headroom)) for h in range(24)]
    return run(d, counts, reserved) | {"counts": counts}
```

autoscaling을 쓰는 두 전략은 모두 요청의 1.9퍼센트를 놓칩니다. reserved 2대가 가장 싼 방법은 아닙니다(연습 3).

```bash
cd ai-engineering-in-motion
python3 -m pytest phases/16-ai-infrastructure-and-deployment/03-sizing-for-the-cloud -q
python3 phases/16-ai-infrastructure-and-deployment/03-sizing-for-the-cloud/code/main.py
```

## 실제 도구로 보기

AWS와 Azure와 Google Cloud 모두 시간 단위로 사거나 약정해서 할인받는 두 방식을 팝니다. autoscaler도 각각 제공합니다. 실제 가격은 각 가격 페이지에 있으니 `ON_DEMAND`와 `RESERVED`에 넣고 다시 돌려 보세요.

Sources: [AWS EC2 Auto Scaling](https://docs.aws.amazon.com/autoscaling/ec2/userguide/what-is-amazon-ec2-auto-scaling.html),
[AWS EC2 pricing](https://aws.amazon.com/ec2/pricing/),
[Google Cloud compute pricing](https://cloud.google.com/compute/all-pricing),
[Azure pricing](https://azure.microsoft.com/en-us/pricing/).

## 결과물

`outputs/skill-cloud-sizing-check.md`는 서비스의 부하 곡선에 맞춰 용량을 잡고 값을 내는 방식을 비교합니다.

## 연습 문제

1. 하루 24시간 중 18시간 바쁜 instance가 있습니다. on demand와 reserved로 각각 얼마입니까?
2. `code/main.py`에서 `headroom: float = 1.2`를 `headroom: float = 1.5`로 바꾸세요. 무엇이 어떻게 바뀝니까?
3. 밤에도 3대가 늘 돕니다. `reserved=need(min(d))`를 `reserved=3`으로, 다음에는 `reserved=4`로 바꾸세요. 어느 쪽이 더 쌉니까?

<details><summary>정답</summary>

1. on demand는 18 x 1.0 = 18이고 reserved는 24 x 0.6 = 14.4입니다. 18 / 24는 하루의 75퍼센트라서 reserved가 낫습니다.
2. autoscale의 비용은 143에서 168로 늘고 놓친 요청은 1.9%에서 1.0%로 줍니다. headroom을 늘리면 돈을 더 내고 덜 놓칩니다.
3. 3대가 114.2로 가장 쌉니다. 4대는 네 번째가 밤에 놀아서 117.6이지만 놓치는 요청은 1.0%로 줄어듭니다.

사이트 미션: 여전히 도움이 되지만 143이 138.2로 조금 줄 뿐입니다. 이 2대는 24시간 내내 돌아서 새 손익분기인 90퍼센트를 넘습니다.

</details>
