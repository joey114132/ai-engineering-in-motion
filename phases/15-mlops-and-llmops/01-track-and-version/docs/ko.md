# 추적과 버전 관리 (Track and Version)

> 학습 실행을 전부 기록하고 모델마다 정확한 바이트로 이름을 붙여 최고의 모델을 찾고 다시 만듭니다.

**유형:** 만들기   **선수 지식:** gradient descent로 학습하는 반복문   **시간:** 약 15분

![추적과 버전 관리 (Track and Version) 표지 그림](../assets/cover.jpg)

*AI로 만든 그림 (Z-Image Turbo)*

## 쉽게 말하면

케이크를 구우면서 매번 오븐 온도를 바꾸면 세 번째가 제일 좋았다는 기억만으로는 부족해요. 결과 옆에 온도를 적어 두지 않았다면 다음 주에 같은 케이크를 다시 구울 수 없어요.

tracking은 모델 실행을 위한 그 공책이에요. versioning은 다 구운 케이크에 붙이는 라벨이에요. 라벨은 재료 전체의 fingerprint라서 한 꼬집만 달라져도 새 라벨이 생겨요.

## 핵심 용어

- **Run**: 한 가지 설정으로 한 번 해 보는 학습 시도입니다.
- **Experiment tracking**: 실행마다 설정과 사용한 데이터와 얻은 점수를 적어 두는 일입니다.
- **Hash**: 바이트에서 계산한 짧은 fingerprint입니다. 같은 바이트는 늘 같은 hash를 내고 조금만 바뀌어도 다른 hash가 나옵니다.
- **Model registry**: 저장한 모델마다 이름과 번호 붙은 버전을 주는 목록입니다.
- **Reproducible**: 같은 설정과 같은 데이터로 다시 돌렸을 때 같은 결과가 나오는 성질입니다.

## 문제

월요일에 learning rate 여섯 개를 시도해서 제일 좋은 것을 골랐습니다. 금요일에 동료가 어떤 설정이 이겼고 어떤 데이터를 썼는지 묻습니다. 기록이 없으면 아무도 대답할 수 없고 같은 이름으로 덮어쓴 모델 파일은 예전 것과 똑같아 보입니다.

## 개념

모델은 어떤 실행이 만들었는지 말할 수 있고 다시 만들 수 있어야 쓸모가 있습니다.

```text
기록, 실행마다 한 줄
learning rate   마지막 loss
0.02            1.216
0.05            0.410
0.1             0.097
0.3             0.01045
0.5             0.01032   가장 낮음: 최고 실행
1.2             3e11      폭발했지만 기록함

버전은 바이트로 정함
"weights-A" 저장  hash 7a2c...  새것: 버전 1
"weights-A" 저장  hash 7a2c...  같음: 버전 1
"weights-a" 저장  hash 1761...  새것: 버전 2
```

[![학습 실행 여섯 개가 차례로 그려지고 최고 실행이 주황색이 되는 영상](../assets/clip.gif)](../assets/clip.mp4)

*파란색은 지금 학습하는 실행, 회색은 끝난 실행, 마지막의 주황색은 최고 실행입니다. 첫 실행이 끝난 뒤부터 아래 글자(best so far)는 지금까지의 최고 기록입니다.*

![학습하고 기록하고 저장한 뒤 최고 실행을 고르는 흐름](../assets/diagram-run-log.gif)

*실행(파란색)마다 한 줄을 기록하므로(보라색) 최고 실행(초록색)은 찾아보기만 하면 됩니다.*

![fingerprint가 다른 weights 파일 둘이 버전 1과 2가 된다](../assets/diagram-content-version.gif)

*글자 하나를 바꾸면(노란색) fingerprint가 달라져서 버전 2(초록색)가 생깁니다.*

![learning rate 여섯 개의 loss 곡선과 최종 loss](../assets/fig-sweep.gif)

*주황색이 최고 실행인 learning rate(lr) 0.5입니다. lr 1.2는 치솟습니다.*

<details><summary>The math (optional)</summary>

모델은 `y = w*x + b`이고 loss는 `mean((w*x + b - y)^2)`입니다. gradient descent는 `lr`이 `2 / λmax`보다 작을 때만 안정합니다. `λmax`는 loss의 가장 큰 curvature입니다.

이 데이터에서 `λmax`는 2.10이라 한계는 0.95입니다. lr 0.9에서는 loss가 4.89에서 0.014로 내려갑니다. lr 1.2에서는 3e11 근처에서 끝납니다.

</details>

## 만들기

실행마다 JSON 한 줄을 남기고 최고 실행은 그 줄들의 최솟값입니다.

```python
# log_run("runs.jsonl", {"lr": 0.5}, {"loss": 0.0103}, "<data hash>") adds one line
def log_run(path, params, metrics, data):
    with Path(path).open("a") as f:
        f.write(json.dumps({"params": params, "metrics": metrics, "data": data}) + "\n")

# losses 1.216, 0.0103, 3e11 -> the run with 0.0103
def best_run(path, metric="loss"):
    return min(read_runs(path), key=lambda r: r["metrics"][metric])
```

버전은 바이트의 hash입니다. 같은 바이트는 새 버전이 아닙니다.

```python
# inside class Registry
# add("clf", b"A") -> 1, add("clf", b"B") -> 2, add("clf", b"A") -> 1
def add(self, name, blob):
    versions = self.models.setdefault(name, [])
    h = digest(blob)
    if h not in versions:  # identical bytes are not a new version
        versions.append(h)
    return versions.index(h) + 1
```

```bash
cd ai-engineering-in-motion
python3 -m pytest phases/15-mlops-and-llmops/01-track-and-version -q
python3 phases/15-mlops-and-llmops/01-track-and-version/code/main.py
```

## 실제 도구로 보기

MLflow tracking은 실행마다 params와 metrics를 기록하고 DVC는 데이터와 모델 파일을 hash로 버전 관리합니다.

Sources: [MLflow tracking](https://mlflow.org/docs/latest/ml/tracking/), [DVC get started](https://dvc.org/doc/start).

## 결과물

`outputs/skill-run-log-check.md`는 프로젝트에서 빠진 실행 기록과 버전이 없는 모델 파일을 점검합니다.

## 연습 문제

1. 한 이름 아래에 파일 A, B, A, C를 차례로 저장합니다. 저장할 때마다 몇 번 버전이 됩니까?
2. 기록에 정확도 0.80, 0.91, 0.85가 있습니다. `best_run(path, "accuracy")`는 무엇을 돌려주고 무엇이 잘못입니까?
3. `code/main.py`에서 `rng.gauss(0, 0.1)`을 `rng.gauss(0, 0.2)`로 바꿔 데이터를 더 들쭉날쭉하게 만드세요. 이제 어느 learning rate가 이기고 그 loss는 높아집니까, 낮아집니까?

<details><summary>정답</summary>

1. 1, 2, 1, 3입니다. 두 번째 A는 바이트가 같아서 그대로 버전 1입니다.
2. 가장 나쁜 0.80짜리 실행을 돌려줍니다. `best_run`은 최솟값을 고르므로 loss에는 맞고 정확도에는 틀립니다.
3. 그대로 0.5지만 loss는 0.0103에서 0.0413으로 높아집니다. 데이터의 잡음은 어떤 직선으로도 없앨 수 없는 오차입니다.

사이트 미션: 아닙니다. 0.9는 0.0141로 끝나서 0.0103보다 높습니다. 걸음이 너무 커서 가장 낮은 곳을 지나쳐 왔다 갔다 합니다.

</details>
