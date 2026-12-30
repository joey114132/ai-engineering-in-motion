# 릴리스 gate (Gate Every Release)

> 새 모델을 운영 중인 모델과 같은 예시로 채점하고 중요한 곳 어디서든 나빠지면 막습니다.

**유형:** 만들기   **선수 지식:** 정확도와 train/test 분리   **시간:** 약 15분

![릴리스 gate (Gate Every Release) 표지 그림](../assets/cover.jpg)

*AI로 만든 그림 (Z-Image Turbo)*

## 쉽게 말하면

학교 급식실이 새 조리사를 쓰기 전에 시험을 봐요. 두 조리사가 같은 요리를 만들면 선생님이 모든 요리를 채점하고 알레르기 없는 요리는 따로 채점해요. 평균이 더 높아도 알레르기 없는 요리를 망치는 조리사는 돌려보내요. 그 요리에 기대는 학생들이 피해를 보기 때문이에요.

release gate는 그 맛 시험을 배포 전에 컴퓨터가 치르는 거예요.

## 핵심 용어

- **Golden set**: 모든 모델을 같은 방식으로 채점하려고 고정해 둔 라벨 붙은 예시 모음입니다.
- **Baseline**: 지금 운영 중인 모델입니다. 후보의 점수가 이보다 눈에 띄게 나쁘면 막힙니다.
- **Slice**: 드문 입력처럼 공통된 성질을 가진 예시 묶음으로 따로 채점합니다.
- **Release gate**: 후보가 baseline보다 점수가 나쁘면 릴리스를 막는 검사입니다.
- **CI**: 코드나 모델이 바뀔 때마다 검사를 자동으로 돌리는 서버입니다.

## 문제

새 모델이 평균으로는 옛 모델보다 좋아서 금요일에 배포합니다. 새 모델이 이제 틀리는 드문 입력은 일부 사용자에게 가장 중요한 입력입니다. 평균이 그것을 가렸고 릴리스 전에 아무도 rare slice를 보지 않았습니다.

## 개념

gate는 "더 좋아 보인다"를 배포 전에 돌아가는 규칙으로 바꿉니다.

```text
같은 예시 400개에서 맞힌 수

            common      rare      overall
baseline    320중 256   80중 59   400중 315
후보        320중 268   80중 50   400중 318

overall: 0.7875에서 0.795로, 0.0075 오름
rare:    0.7375에서 0.625로, 0.1125 내림

허용하는 하락: overall 0.01, slice마다 0.03
0.1125는 0.03보다 크므로 막힘(BLOCKED)
```

[![후보 세 개가 세 막대 묶음에서 baseline 선과 비교되어 PASS 또는 BLOCKED를 받는 영상](../assets/clip.gif)](../assets/clip.mp4)

*점선은 baseline입니다. 선 아래에서 멈춘 막대는 주황색이 되고 그 후보는 막힙니다(BLOCKED).*

![후보와 golden set이 gate에 도착해 통과하거나 막히는 흐름](../assets/diagram-release-gate.gif)

*gate(보라색)는 후보를 통과시키거나(PASS, 초록색) 종료 코드 1로 막습니다(BLOCKED, 빨간색).*

![overall은 올랐는데 rare slice 점수는 떨어진 그림](../assets/diagram-average-hides-slice.gif)

*overall(초록색)은 올랐지만 rare slice(빨간색)는 떨어졌습니다.*

![baseline과 후보 셋의 overall 및 slice별 정확도](../assets/fig-scores-by-group.gif)

*회색이 baseline입니다. 초록색 후보만 모든 그룹에서 baseline보다 낫습니다.*

<details><summary>The math (optional)</summary>

예시 하나는 overall 점수를 0.0025 움직이고 rare 점수를 0.0125 움직입니다. 둘 다 허용하는 하락보다 작으므로 예시 하나가 뒤집혀도 막히지 않습니다.

위 상자의 후보는 40개를 고치고 37개를 망가뜨리므로 overall이 3 / 400만큼 오릅니다.

</details>

## 만들기

gate는 baseline과 후보를 같은 행으로 비교하고 어긴 규칙을 모두 나열합니다.

```python
# gate(BASELINE, better_on_both, rows) -> []          nothing broken
# gate(BASELINE, tuned_for_majority, rows)
#   -> ["rare 0.6250 is below baseline 0.7375"]
def gate(base, cand, rows, tol=0.01, slice_tol=0.03):
    b, c = scores(base, rows), scores(cand, rows)
    fails = [f"overall {c['overall']:.4f} is below baseline {b['overall']:.4f}"] if c["overall"] < b["overall"] - tol else []
    return fails + [f"{s} {c[s]:.4f} is below baseline {b[s]:.4f}" for s in SLICES if c[s] < b[s] - slice_tol]
```

CI에는 종료 코드만 있으면 됩니다. 0이면 pipeline이 계속 갑니다.

```python
# prints PASS and returns 0, or prints BLOCKED and returns 1
def run_ci(base, cand, rows):
    fails = gate(base, cand, rows)
    print("PASS" if not fails else "BLOCKED: " + "; ".join(fails))
    return 1 if fails else 0
```

```bash
cd ai-engineering-in-motion
python3 -m pytest phases/15-mlops-and-llmops/03-gate-every-release -q
python3 phases/15-mlops-and-llmops/03-gate-every-release/code/main.py
```

## 실제 도구로 보기

GitHub Actions workflow는 pull request마다 `main.py` 같은 스크립트를 돌리고 실패한 종료 코드가 merge를 멈춥니다.

Sources: [GitHub Actions docs](https://docs.github.com/en/actions),
[Google Cloud, MLOps pipelines](https://cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning).

## 결과물

`outputs/skill-release-gate-check.md`는 pipeline에서 빠진 baseline과 slice와 차단 규칙을 점검합니다.

## 연습 문제

1. 예시가 50개인 slice가 있습니다. baseline은 40개, 후보는 38개를 맞힙니다. gate가 막습니까?
2. `code/main.py`에서 `slice_tol: float = 0.03`을 `slice_tol: float = 0.15`로 바꾸세요. 이제 어느 후보가 통과합니까?
3. 후보가 예시 200개 중 10개를 고치고 4개를 망가뜨립니다. overall 정확도는 얼마나 변합니까?

<details><summary>정답</summary>

1. 막습니다. 40 / 50 = 0.80이고 38 / 50 = 0.76이라 0.04가 떨어져서 0.03을 넘습니다.
2. 다수에 맞춘 후보(tuned for the majority)입니다. 0.1125의 하락이 이제 허용됩니다. 과하게 맞춘 후보(over-tuned)는 overall 점수 때문에 여전히 막힙니다.
3. (10 - 4) / 200 = 0.03만큼 오릅니다.

사이트 미션: overall 0.830, common 0.825, rare 0.850으로 통과합니다. 셋 다 baseline보다 높습니다.

</details>
