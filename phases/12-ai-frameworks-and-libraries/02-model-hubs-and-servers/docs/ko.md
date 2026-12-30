# 모델 허브와 서버 (Model Hubs and Servers)

> 정확한 모델 버전을 내려받고 여러 사람이 쓰는 동안 GPU를 놀리지 않는 방법을 만들어 봅니다.

**유형:** 만들기   **선수 지식:** 체인과 그래프   **시간:** 약 15분

![모델 허브와 서버 (Model Hubs and Servers) 표지 그림](../assets/cover.jpg)

*AI로 만든 그림 (Z-Image Turbo)*

## 쉽게 말하면

model hub는 판본을 모아 둔 도서관이에요. 브랜치 이름은 "최신 판본"을 뜻하고 commit id는 그중 딱 한 판본을 가리켜요.

model server는 의자가 몇 개 없는 카페와 같아요. 한 팀이 모두 같이 나가야 한다면 빨리 먹은 사람도 가장 느린 사람이 끝날 때까지 자리에 앉아 기다려야 해요. 좋은 카페는 의자가 하나 비는 순간 기다리던 손님을 앉혀요.

## 핵심 용어

- **Hub**: 모델 파일을 버전이 붙은 폴더에 모아 두고 프로그램이 내려받게 해 주는 웹사이트입니다.
- **Commit id**: 그 파일들의 저장된 버전 하나를 정확히 가리키는 코드입니다. 절대 바뀌지 않습니다.
- **Slot**: 실행 중인 batch에서 모델이 답 하나를 쓰는 자리 하나입니다.
- **Continuous batching**: batch 전체가 끝나기를 기다리지 않고 답이 끝나는 순간 서버가 그 slot을 다시 채우는 방식입니다.
- **KV cache**: 모델이 이미 읽은 내용을 담아 두는 메모리라서 새 token마다 다시 읽지 않아도 됩니다.

## 문제

사용자 여섯 명이 길이가 서로 다른 답을 요청합니다. 세 명씩 고정된 묶음으로 일하는 서버는 짧은 답이 긴 답을 기다리게 만듭니다. 같은 GPU로 더 빨리 끝내려면 어떻게 해야 할까요?

## 개념

실제 AI 제품은 고정된 모델 하나를 내려받아 많은 사용자에게 서비스하므로 놀고 있는 slot은 누군가의 대기 시간이 됩니다.

```text
8, 2, 2, 7, 2, 2 token짜리 답, slot 3개

정적: 세 개씩 묶어 함께 끝남
묶음 1은 가장 긴 답에 맞춤:   8단계
묶음 2는 7단계 더:    8 + 7 = 15단계

연속: 빈 slot을 바로 다시 채움
slot 0:  8             8단계에 끝
slot 1:  2 + 7         9단계에 끝
slot 2:  2 + 2 + 2     6단계에 끝

busy = 쓴 token / (단계 수 x slot 수)
정적:  23 / (15 x 3) = 51%
연속:  23 / (9 x 3)  = 85%
```

[![여섯 개의 답이 슬롯 세 개를 채우는 정적 batching과 연속 batching 영상](../assets/clip.gif)](../assets/clip.mp4)

*색마다 답 하나이고 회색 빗금은 기다리는 slot입니다. 위의 정적 batching(static batches)은 15단계, 아래의 연속 batching은 9단계에 끝납니다.*

![브랜치 이름이 고정된 commit id로 이어지는 흐름](../assets/diagram-hub.gif)

*브랜치(노란색)는 움직일 수 있고 commit id(초록색)는 고정되어 있으므로 commit id를 적어 둡니다.*

![scheduler가 slot을 다시 채우고 KV block을 나눠 주는 흐름](../assets/diagram-server.gif)

*scheduler(보라색)가 slot(초록색)을 다시 채우고 KV block(노란색)을 나눠 줍니다.*

![답마다 끝나는 단계와 KV 메모리 사용량 비교](../assets/fig-latency-and-memory.gif)

*왼쪽은 답이 끝나는 단계로 정적(static, 주황색)과 연속(continuous, 파란색)입니다. 오른쪽은 메모리로 미리 잡아 두기(reserve the max, 주황색)와 작은 block(paged blocks, 파란색)입니다.*

<details><summary>The math (optional)</summary>

KV cache는 token마다 한 칸을 씁니다. 답마다 8칸을 잡으면 6 × 8 = 48칸입니다. 크기 2인 block은 4 + 1 + 1 + 4 + 1 + 1 = 12개가 필요하므로 23칸을 쓰는 데 24칸을 잡습니다.

</details>

## 만들기

같은 repo를 다시 push하면 브랜치는 움직이지만 옛 commit id는 여전히 옛 파일을 돌려줍니다.

```python
# inside class Hub
# pull("org/tiny") -> the newest id and its files
# pull("org/tiny", "b52feb4") -> always the same files
def pull(self, repo, ref="main"):
    cid = self.branches.get((repo, ref), ref)  # a branch name, or already an id
    return cid, self.commits[(repo, cid)]
```

연속 scheduler는 빈 slot을 채우고 한 단계 나아간 뒤 답이 끝난 slot을 비웁니다.

```python
# continuous([5, 1, 3], 2) -> {1: (1, 0, 1), 2: (1, 1, 4), 0: (0, 0, 5)}
# reply 2 took slot 1 from step 1 to step 4
def continuous(lengths, slots):
    free, waiting, running, out, t = list(range(slots)), list(range(len(lengths))), {}, {}, 0
    while waiting or running:
        while waiting and free:
            running[waiting.pop(0)] = [free.pop(0), t, 0]
        t += 1
        for i in list(running):
            s, t0, done = running[i]
            if done + 1 == lengths[i]:     # finished: note it and free the slot
                out[i] = (s, t0, t)
                free = sorted(free + [s])
                del running[i]
            else:
                running[i][2] += 1         # one more token written
    return out
```

```bash
cd ai-engineering-in-motion
python3 -m pytest phases/12-ai-frameworks-and-libraries/02-model-hubs-and-servers -q
python3 phases/12-ai-frameworks-and-libraries/02-model-hubs-and-servers/code/main.py
```

## 실제 도구로 보기

Hugging Face는 대표적인 model hub이고 `huggingface_hub`로 Python에서 내려받습니다. Transformers는 `pipeline` 호출 하나로 사전 학습된 모델을 불러옵니다. vLLM은 PagedAttention과 continuous batching으로 GPU에서 서비스합니다.
Ollama는 quantized 모델을 노트북에서 실행합니다.

Sources: [Hugging Face Hub documentation](https://huggingface.co/docs/hub/index),
[Transformers documentation](https://huggingface.co/docs/transformers/index),
[PagedAttention paper](https://arxiv.org/abs/2309.06180), [Ollama](https://ollama.com/).

## 결과물

`outputs/skill-pick-a-model-server.md`는 모델 버전을 고정하고 노트북 실행기와 GPU 서버 중 무엇을 쓸지 고릅니다.

## 연습 문제

1. 5, 1, 1, 3 token짜리 답이 slot 2개를 씁니다. 두 방식은 각각 언제 끝납니까?
2. `code/main.py`에서 `L = [8, 2, 2, 7, 2, 2]`를 `L = [4, 4, 4, 4, 4, 4]`로 바꾸세요. 두 방식이 왜 비깁니까?
3. `main`에 새 파일을 push했습니다. `main`으로 `pull`하면 무엇이 오고 옛 commit id로 하면 무엇이 옵니까?

<details><summary>정답</summary>

1. 정적은 5, 1과 1, 3으로 묶여 5 + 3 = 8단계입니다. 연속은 slot 0이 5, slot 1이 1 + 1 + 3 = 5를 맡아 5단계입니다.
2. 둘 다 8단계이고 busy는 100%입니다. 먼저 끝나는 답이 없어서 다시 채울 빈 slot이 생기지 않습니다.
3. `main`으로는 새 파일이 오고 옛 id로는 옛 파일이 옵니다.

사이트 미션: 정적은 8 + 7 + 2 = 17단계이고 연속은 12단계입니다. slot이 줄면 둘 다 느려지지만 busy는 연속이 96%, 정적이 68%입니다.

</details>
