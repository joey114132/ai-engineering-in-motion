# 노이즈에서 시작하는 디퓨전 (Diffusion from Noise)

> 한 번에 노이즈를 조금만 지우는 모델이 어떻게 새로운 것을 만들어 내는지 봅니다.

**유형:** 만들기   **선수 지식:** 확률, 정규분포   **시간:** 약 20분

![노이즈에서 시작하는 디퓨전 (Diffusion from Noise) 표지 그림](../assets/cover.jpg)

*AI로 만든 그림 (Z-Image Turbo)*

## 쉽게 말하면

사진이 TV 지직거림으로 아주 조금씩 녹아 사라지는 장면을 떠올려 보세요. 디퓨전 모델은 그 필름을 거꾸로 돌리는 법을 배워요.

순수한 지직거림에서 시작해 한 단계마다 조금씩 닦아요. 작은 단계를 많이 거치면 새 그림이 나타나요. 닦을 때마다 모델이 본 적 있는 모양 쪽으로 지직거림이 살짝 밀리기 때문이에요.

## 핵심 용어

- **Noise schedule**: 단계마다 무작위 노이즈를 얼마나 더할지 적은 목록입니다.
- **Forward process**: schedule에 따라 노이즈를 더해서 원본이 거의 남지 않을 때까지 가는 과정입니다.
- **Denoiser**: 노이즈가 섞인 입력에서 어느 부분이 노이즈인지 짐작하는 모델입니다.
- **Reverse process**: 순수한 노이즈에서 시작해 단계마다 denoiser로 조금씩 노이즈를 지워 새 sample을 만드는 과정입니다.

## 문제

그림을 한 번에 만들기는 어렵습니다. 모델이 모든 세부를 한꺼번에 맞춰야 하기 때문입니다. 아무것도 없는 곳에서 무언가를 만드는 더 쉬운 방법은 없을까요?

## 개념

학습은 진짜 데이터에 노이즈를 더하고 denoiser에게 그 노이즈를 찾게 합니다. 만들 때는 필름을 거꾸로 돌립니다.

```text
숫자 하나 x0 = 2를 30단계로 건너뛰기
신호 가중치 0.56, 노이즈 가중치 0.83
뽑힌 노이즈는 0.5

더하기:   0.56 x 2 + 0.83 x 0.5
        = 1.12 + 0.415 = 1.535

노이즈를 알면 되돌리기:
(1.535 - 0.83 x 0.5) / 0.56
        = 1.12 / 0.56 = 2

1단계 뒤 신호 가중치:     0.999
30단계 뒤:                0.56
60단계 뒤:                0.09
```

[![두 값에 있던 점이 노이즈로 번졌다가 다시 두 무리로 모이는 영상](../assets/clip.gif)](../assets/clip.mp4)

*주황색 점은 노이즈가 더해지며(adding noise) 번지고 파란 점은 노이즈를 지우며(removing noise) 다시 모입니다. 세로 점선은 두 데이터 점의 자리입니다.*

![학습하려면 노이즈를 더하고 만들려면 노이즈를 지운다](../assets/diagram-noise-chain.gif)

*진짜 데이터(파란색)가 노이즈(빨간색)로 바뀝니다. denoiser(보라색)가 노이즈를 짐작하고 단계마다 조금씩 지웁니다(초록색).*

![어떤 노이즈 수준이든 한 번에 건너뛰기](../assets/diagram-noise-jump.gif)

*공식 하나가 신호(파란색)와 노이즈(빨간색)를 어느 단계에든 맞게 섞습니다.*

![신호는 줄고 노이즈는 늘며 sample은 두 점에 모인다](../assets/fig-signal-and-samples.gif)

*왼쪽에서 노이즈(noise added, 주황색)가 늘수록 신호(signal kept, 파란색)가 줄어듭니다. 오른쪽에서 순수한 노이즈(회색)가 두 데이터 점(파란색)으로 모입니다.*

<details><summary>The math (optional)</summary>

`alpha_bar`를 `1 - beta`의 누적곱이라 하면 한 번의 건너뛰기는 `x_t = sqrt(alpha_bar) * x0 + sqrt(1 - alpha_bar) * eps`입니다. 두 가중치를 제곱해서 더하면 1입니다.

`eps`를 알면 `x0 = (x_t - sqrt(1 - alpha_bar) * eps) / sqrt(alpha_bar)`이므로 학습은 denoiser가 `eps`를 짐작하게 가르칩니다.

여기서는 데이터가 두 점뿐이라 짐작이 정확하고 장난감은 그 둘로만 돌아갑니다. 실제 모델은 신경망으로 짐작을 배우고 많은 그림으로 배우면 새로운 자리에 내려앉을 수 있습니다.

</details>

## 만들기

건너뛰기 공식과 거꾸로 가는 한 단계는 각각 numpy 한 줄입니다.

```python
# t counts from 0, so t = 29 is step 30
# q_sample(2, 29, 0.5) -> 1.535
def q_sample(x0, t, eps):
    return np.sqrt(ALPHA_BARS[t]) * x0 + np.sqrt(1 - ALPHA_BARS[t]) * eps

# sample(2000)[-1] -> 2,000 numbers, each 2 or -2
def sample(n, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)          # pure noise
    path = [x]
    for t in range(T - 1, -1, -1):  # from the last step back to the first
        x = reverse_step(x, t, rng)
        path.append(x)
    return np.array(path)  # row 0 is the noise, the last row the finished samples
```

`reverse_step`은 노이즈 짐작으로 한 단계만큼 지운 다음 새 무작위를 조금 더합니다.

```bash
cd ai-engineering-in-motion
python3 -m pytest phases/09-generative-ai/02-diffusion-from-noise -q
python3 phases/09-generative-ai/02-diffusion-from-noise/code/main.py
```

## 실제 도구로 보기

Diffusers 라이브러리는 같은 반복을 scheduler가 달린 pipeline으로 묶어 둡니다. scheduler의 `beta`와 `alpha_bar`를 이 레슨과 맞춰 보세요.

![실제 잡음 제거 한 번을 여섯 장면으로 본 것. 색 잡음에서 산과 호수로 바뀐다](../assets/real-denoise.jpg)

*실제 Z-Image Turbo 실행을 8단계 중 1, 2, 3, 4, 6, 8단계 뒤에 본 그림입니다 (AI로 만든 그림).*

Sources: [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239),
[Diffusers schedulers](https://huggingface.co/docs/diffusers/api/schedulers/overview),
[Z-Image Turbo](https://huggingface.co/Comfy-Org/z_image_turbo).

## 결과물

`outputs/skill-diffusion-check.md`는 디퓨전 설정을 설명하고 점검하도록 도와줍니다.

## 연습 문제

1. x0 = -2를 노이즈 1로 30단계로 건너뛰세요. 노이즈가 낀 값은 얼마입니까? 그다음 되돌려 보세요.
2. `code/main.py`에서 `0.15, T`를 `0.3, T`로 바꾸세요. 30단계에 남는 신호가 늘지 줄지 예측한 다음 실행하세요.
3. `MODE = 2.0`을 `MODE = 3.0`으로 바꾸세요. sample은 어디에 모입니까?

<details><summary>정답</summary>

1. 0.56 x (-2) + 0.83 x 1 = -0.29입니다. 되돌리면 (-0.29 - 0.83) / 0.56 = -2입니다.
2. 줄어듭니다. 단계마다 노이즈가 더 많이 더해지므로 0.56이 아니라 0.308이 남습니다.
3. 3과 -3에 모입니다. 출력의 mean |x|(크기의 평균)가 3.0이 됩니다.

사이트 미션: 60단계에서는 4,000개 중 1,994개, 10단계에서는 1,957개로 두 번 다 절반쯤입니다. 순수한 노이즈가 0을 가운데 두고 고르게 퍼져 있어서 양쪽에 절반씩 모입니다.

</details>
