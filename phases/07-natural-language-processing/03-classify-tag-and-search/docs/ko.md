# 분류와 태깅과 검색 (Classify, Tag and Search)

> 흔한 글 작업 세 가지가 밑바닥에서는 같은 세기 아이디어입니다.

**유형:** 만들기   **선수 지식:** 토큰과 임베딩, 어텐션   **시간:** 약 15분

![분류와 태깅과 검색 (Classify, Tag and Search) 표지 그림](../assets/cover.jpg)

*AI로 만든 그림 (Z-Image Turbo)*

## 쉽게 말하면

고객센터에는 메시지가 수천 개 들어와요. 누군가 그것을 분류하고 안에 든 이름과 장소를 짚고 새 질문에 맞는 옛 답을 찾아야 해요.

세 가지 모두 세어서 할 수 있어요. 어떤 낱말이 어떤 라벨과 함께 나오는지, 어떤 단서가 어떤 이름과 함께 나오는지, 어떤 낱말이 맞춰 볼 만큼 드문지를 세요.

## 핵심 용어

- **Classification**: 글 전체에 billing이나 tech 같은 라벨 하나를 붙이는 일입니다.
- **Entity tagging**: 낱말마다 사람, 장소, 해당 없음 같은 태그를 붙이는 일입니다.
- **TF-IDF**: 한 문서에서 자주 나오지만 전체 문서에서는 드문 낱말일수록 높은 낱말 가중치입니다.
- **Cosine similarity**: 두 vector가 같은 방향을 얼마나 가리키는지를 나타내며 가중치가 음수가 아니면 0에서 1입니다.
- **Semantic search**: 같은 낱말이 아니라 뜻으로 문서를 찾는 일이며 보통 embedding을 씁니다.

## 문제

메시지는 사람이 읽는 속도보다 빨리 들어옵니다. 어떤 목록에도 없는 새 도시나 고객 이름이 나오고 고객은 도움말 페이지에 없는 말로 환불을 요청합니다. 각 경우를 처리하는 가장 작은 도구는 무엇일까요?

## 개념

세 작업 모두 글을 세기로 바꾸고 그 세기를 비교합니다. 라벨 하나가 이기거나 태그 하나가 이기거나 문서 하나가 가장 높은 점수를 받습니다.

```text
도움말 6쪽에서 refund my payment 찾기

refund는 1쪽에만 있음:   가중치 2.25
the는 4쪽에 있음:        가중치 1.34
my, payment는 어디에도 없어서 건너뜀

환불 안내 쪽에는 refund가 두 번 나옴
refund의 무게:      2 x 2.25 = 4.50
이 쪽 무게 목록 전체의 길이:   7.29
점수 = 4.50 / 7.29 = 0.62
나머지 5쪽에는 refund가 없음: 0
환불 안내 쪽이 1등
```

[![질의에 낱말을 더하면 검색 결과 순서가 바뀌는 영상](../assets/clip.gif)](../assets/clip.mp4)

*가장 잘 맞는 문서는 주황색이고 나머지는 파란색입니다. `invoice`를 더하면 카드 문서(update card)가 맨 위로 올라갑니다.*

![naive Bayes 모델 하나가 글에 라벨을 붙이고 token에 태그를 붙인다](../assets/diagram-one-model.gif)

*세기 모델 하나(보라색)가 글 전체(whole text)에 라벨(초록색)을 붙이거나 낱말마다(each token) 태그(주황색)를 붙입니다.*

![TF-IDF 가중치, cosine 점수, 정렬된 목록](../assets/diagram-tfidf-search.gif)

*낱말 가중치(파란색)가 vector(보라색)가 되고 cosine 점수(초록색)가 문서의 순위를 정합니다.*

![정답 라벨의 확률과 idf 가중치](../assets/fig-probability-and-idf.gif)

*왼쪽에서 파란색은 billing(요금) 티켓이고 주황색은 tech(기술) 티켓이고 막대 길이는 정답 라벨에 준 확률입니다. 오른쪽에서는 드문 낱말일수록 무겁습니다.*

<details><summary>The math (optional)</summary>

naive Bayes는 `log P(label) + Σ log P(word | label)`이 가장 큰 라벨을 고릅니다. 어떤 낱말도 확률이 0이 되지 않도록 모든 세기에 1을 더합니다. "refund my card"의 billing 확률은 0.98이고 시험 티켓 6개 중 6개가 맞습니다.

가중치는 `idf = ln((1 + N) / (1 + df)) + 1`입니다. `N`은 문서 수이고 `df`는 그 낱말이 있는 문서 수입니다. cosine은 내적을 두 길이의 곱으로 나눈 값입니다.

</details>

## 만들기

같은 세기 모델이 글에 라벨을 붙이고 두 단서로 token에 태그를 붙입니다. 두 단서는 대문자로 시작하는지와 바로 앞 낱말입니다.

```python
# TRAIN holds 6 billing and 6 tech tickets
# train(TRAIN) -> label counts 6 and 6, plus word counts per label
def train(examples):
    cls, cnt = Counter(y for _, y in examples), defaultdict(Counter)
    for f, y in examples:
        cnt[y].update(f)  # "refund my card" adds 1 to each of its words
    return cls, cnt

# search("refund my payment", DOCS)[0] -> (0, 0.62): page number, score
def search(query, docs):
    w = idf(docs)  # rare words get a high weight
    return sorted(((i, cos(vec(query, w), vec(d, w))) for i, d in enumerate(docs)), key=lambda p: -p[1])
```

```bash
cd ai-engineering-in-motion
python3 -m pytest phases/07-natural-language-processing/03-classify-tag-and-search -q
python3 phases/07-natural-language-processing/03-classify-tag-and-search/code/main.py
```

## 실제 도구로 보기

scikit-learn의 `TfidfVectorizer`가 같은 vector를 만들고 spaCy는 학습된 tagger를 제공합니다. 뜻으로 찾으려면 sentence-transformers가 질의와 문서를 embedding으로 바꿔서 같은 낱말이 없는 바꿔 말하기도 찾아냅니다.

Sources: [scikit-learn text features](https://scikit-learn.org/stable/modules/feature_extraction.html),
[spaCy linguistic features](https://spacy.io/usage/linguistic-features),
[Sentence-BERT](https://arxiv.org/abs/1908.10084),
[semantic search guide](https://www.sbert.net/examples/applications/semantic-search/README.html).

## 결과물

`outputs/skill-text-task-picker.md`는 새 글 문제에서 라벨과 태그와 검색 중 무엇을 고를지 돕습니다.

## 연습 문제

1. `your`는 도움말 6쪽 중 2쪽에 있습니다. `your`, `the`, `refund`를 가중치가 높은 순서로 놓으세요.
2. "get my money back"은 모든 쪽에서 0점입니다. 왜 그렇습니까? 낱말 하나를 바꿔 환불 안내 쪽이 이기게 하세요.
3. `code/main.py`에서 `Lena moved to Oslo`를 `Omar visited Cairo`로 바꾸세요. 어느 태그가 틀렸고 왜 그렇습니까?

<details><summary>정답</summary>

1. `refund`(1쪽), `your`(2쪽), `the`(4쪽) 순서입니다. 가중치는 2.25, 1.85, 1.34입니다.
2. 네 낱말 모두 어느 쪽에도 없습니다. "get my refund back"은 0.62점입니다.
3. Cairo에 LOC(장소)가 아니라 PER(사람)가 붙습니다. 모델은 "visited"를 본 적이 없어서 대문자 단서만 남습니다. 훈련에서 대문자는 사람 5번, 장소 5번이라 동점이고 먼저 나온 라벨이 이깁니다.

사이트 미션: `invoice`가 있으면 카드 문서(번호 2)가 0.47 대 0.36으로 앞섭니다. 빼면 환불 문서(번호 0)가 0.44 대 0.29로 앞섭니다.

</details>
