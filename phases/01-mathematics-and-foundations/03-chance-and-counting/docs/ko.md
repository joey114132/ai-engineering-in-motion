# 확률과 경우의 수 (Chance and Counting)

> 확률 문제를 두 개의 세기로 바꾸는 법과 잘 맞는 검사도 틀릴 수 있는 이유를 배웁니다.

**유형:** 만들기   **선수 지식:** 고등학교 수준 대수, Python 기초   **시간:** 약 15분

![확률과 경우의 수 (Chance and Counting) 표지 그림](../assets/cover.jpg)

*AI로 만든 그림 (Z-Image Turbo)*

## 쉽게 말하면

확률(probability)은 원하는 경우의 수를 모든 경우의 수로 나눈 값이에요. 스팸 필터는 스팸을 거의 다 잡으니까 걸러진 메일은 틀림없이 스팸처럼 보여요.

하지만 메일 대부분은 정상 메일이고 필터는 정상 메일도 조금 걸러내요. 걸러진 더미에는 제대로 잡힌 스팸이 조금 있고 잘못 걸린 정상 메일이 많이 있어요. 걸러진 메일 하나를 판단하려면 필터의 적중률을 믿지 말고 그 더미를 직접 세어 보세요.

## 핵심 용어

- **Probability**: 확률입니다. 어떤 일이 얼마나 일어날 만한지를 0(절대 아님)부터 1(항상)까지로 나타낸 값입니다.
- **Outcome**: 결과입니다. 한 번 해 봤을 때 나올 수 있는 결과 하나이며 주사위 두 개를 한 번 굴린 것이 예입니다.
- **Combination**: 조합입니다. 순서를 따지지 않고 n개 중에서 k개를 고르는 방법입니다.
- **Base rate**: 기본 비율입니다. 검사하기 전에 그 일이 얼마나 흔한지입니다. 전체 메일 중 스팸의 비율이 그 예입니다.
- **Conditional probability**: 조건부 확률입니다. 다른 일이 일어났다는 것을 알 때 어떤 일이 일어날 확률입니다. 걸러졌을 때 스팸일 확률이 그 예입니다.

## 문제

필터는 스팸의 99%와 정상 메일의 5%를 거르고 전체 메일의 2%가 스팸입니다. 메일 하나가 걸러졌습니다. 이 메일이 스팸일 확률은 얼마일까요?

## 개념

많은 AI 시스템이 무언가를 점수 매기거나 걸러냅니다. 그래서 대상이 드물 때 걸러졌다는 것이 무슨 뜻인지 알아야 합니다.

[![걸러진 메일 중 스팸 비율의 추정이 정확한 값에 가까워지는 영상](../assets/clip.gif)](../assets/clip.mp4)

*메일이 무작위라서 추정값(파란 선)은 처음에 흔들리다가 정확한 값(exact, 점선)에 점점 가까워집니다.*

![주사위 두 개를 세어 6분의 1을 얻는 흐름](../assets/diagram-two-counts.gif)

*원하는 경우(Count the ways)와 전체 경우(Count all outcomes)를 센 다음(보라) 나눕니다(Divide, 초록).*

```text
주사위 두 개: 6 x 6 = 36가지
합이 7: 1+6 2+5 3+4 4+3 5+2 6+1
확률: 6 / 36 = 1/6
```

필터에 걸린 메일 더미도 똑같이 세어 봅시다.

```text
메일 10,000통
스팸  2%:   200통, 99%가 걸림: 198
정상 98%: 9,800통,  5%가 걸림: 490

걸린 더미: 198 + 490 = 688
그중 스팸: 198 / 688 = 0.288
```

![메일 만 통을 걸러진 더미로 나눈 모습](../assets/diagram-flagged-pile.gif)

*걸러진 정상 메일(Good but flagged, 빨강)이 걸러진 스팸(Spam flagged, 초록)보다 훨씬 많아서 더미 중 스팸은 약 29%뿐입니다.*

더 까다로운 필터는 정상 메일의 0.5%인 49통만 잘못 거릅니다. 그러면 스팸 비율은 198 / 247, 약 0.80으로 올라갑니다.

![기본 비율에 따른 걸러진 스팸 비율](../assets/fig-flagged-share.gif)

*가로축은 전체 메일 중 스팸의 비율, 세로축은 걸러진 메일 중 스팸의 비율입니다. 스팸이 드물수록 걸러진 메일이 스팸일 가능성은 낮아집니다. 까다로운 필터(파랑)가 처음 필터(주황)보다 높습니다.*

조합의 수는 일일이 적지 않고 셀 수 있습니다. 친구 5명 중 2명을 고를 때 첫 번째는 5가지, 두 번째는 4가지입니다. 이렇게 세면 같은 짝을 AB와 BA로 두 번 세게 되므로 2로 나눕니다.

```text
5 x 4 / (2 x 1) = 10쌍
```

<details><summary>The math (optional)</summary>

`P(스팸 | 걸림)`은 "걸렸을 때 스팸일 확률"이라고 읽습니다. 값은 `0.02 × 0.99 / (0.02 × 0.99 + 0.98 × 0.05) = 0.2878`입니다. 이 식이 베이즈 정리(Bayes' rule)입니다.

n개 중 k개를 고르는 방법은 `n! / (k! (n - k)!)`가지입니다. `5!`은 5 x 4 x 3 x 2 x 1이라는 뜻입니다.

</details>

## 만들기

```python
def bayes(prior, tpr, fpr):
    check(prior, tpr, fpr)  # stops unless all three are between 0 and 1
    # prior: share of mail that is spam (the base rate)
    # tpr: share of spam that is flagged; fpr: share of good mail that is flagged
    return prior * tpr / (prior * tpr + (1 - prior) * fpr)

bayes(0.02, 0.99, 0.05)  # 0.2878, the same as 198 / 688
comb(5, 2)  # 10; main.py prints it as choose
count_outcomes(2, lambda r: sum(r) == 7)  # (36, 6): all rolls r, and those that sum to 7
```

`simulate`는 무작위 메일을 만듭니다. 실행할 때마다 같은 메일이 나옵니다.

```bash
cd ai-engineering-roadmap-guide
python3 -m pytest phases/01-mathematics-and-foundations/03-chance-and-counting -q
python3 phases/01-mathematics-and-foundations/03-chance-and-counting/code/main.py
```

## 실제 도구로 보기

Python에는 `math.comb`와 `random`이 이미 들어 있습니다.

Sources: [Dive into Deep Learning, probability](https://d2l.ai/chapter_preliminaries/probability.html),
[Mathematics for Computer Science](https://courses.csail.mit.edu/6.042/spring18/mcs.pdf).

## 결과물

`outputs/skill-base-rate-check.md`는 검사나 경보에 대한 주장이 대상이 얼마나 드문지를 반영했는지 확인합니다.

## 연습 문제

1. 메일 10,000통의 10%가 스팸이라면 걸린 메일 중 스팸의 비율은 얼마일까요? 손으로 구해 보세요.
2. 주사위 두 개의 합이 10일 확률을 손으로 구해 보세요.
3. `code/main.py` 맨 끝에 `print(count_outcomes(3, lambda r: sum(r) == 10))`을 더하고 실행하세요. 두 숫자는 무엇을 뜻할까요?

<details><summary>정답</summary>

1. 스팸 990통과 정상 메일 450통이 걸립니다. 990 / 1,440은 약 0.69입니다.
2. 4+6, 5+5, 6+4의 3가지이고 전체가 36가지라서 1/12입니다.
3. (216, 27)은 주사위 세 개의 결과가 216가지이고 그중 합이 10인 것이 27가지라는 뜻입니다.

사이트 미션: 더 커집니다. 10,000통 중 스팸 4,950통과 정상 메일 250통이 걸려서 비율은 약 0.95입니다.

</details>
