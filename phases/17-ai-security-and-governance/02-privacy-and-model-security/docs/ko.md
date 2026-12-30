# 개인정보와 모델 보안 (Privacy and Model Security)

> 패턴으로 가리는 redactor가 무엇을 잡고 무엇을 망치는지 보고 모델 파일이 왜 코드를 실행할 수 있는지 알아봅니다.

**유형:** 만들기   **선수 지식:** Python 기초   **시간:** 약 15분

![개인정보와 모델 보안 (Privacy and Model Security) 표지 그림](../assets/cover.jpg)

*AI로 만든 그림 (Z-Image Turbo)*

## 쉽게 말하면

개인정보 보호 도구는 글을 저장하기 전에 개인 정보를 가려요. 전화번호처럼 생긴 것을 모두 검게 칠하는 마커는 날짜도 검게 칠하고 평범한 글로 쓴 이름은 그냥 지나쳐요.

내려받은 모델 파일은 열면 안에 든 쪽지대로 움직이는 택배 상자 같을 수 있어요. 숫자만 든 파일에는 따라 할 쪽지가 없어요.

## 핵심 용어

- **Personal data**: 이름이나 이메일이나 전화번호처럼 사람을 알아볼 수 있는 정보입니다.
- **Redaction**: 글을 기록하거나 다른 곳으로 보내기 전에 개인 정보를 라벨로 바꾸는 일입니다.
- **Pickle**: 객체를 저장하는 Python의 파일 형식입니다. 불러올 때 안에 든 코드가 실행될 수 있습니다.
- **Safe loader**: 파일 속 코드 참조를 모두 거절해서 평범한 데이터만 통과시키는 loader입니다.
- **Supply chain**: 내 코드가 돌기 전에 내려받아 믿게 되는 모델 파일이나 데이터셋 같은 모든 것입니다.

## 문제

지원 봇이 모든 대화를 기록합니다. 그 전에 이메일과 전화번호를 가려야 합니다. 따로 공개 허브에서 모델도 내려받습니다. 단순한 패턴으로 어디까지 갈 수 있고 그 파일을 열면 실제로 무슨 일이 일어날까요?

## 개념

패턴은 의미가 아니라 모양을 보고 파일 형식은 코드를 실을 수 있으므로 믿기 전에 둘 다 확인해야 합니다.

```text
전화번호 패턴을 말로 풀면:
숫자 하나, 숫자나 공백이나 대시 7개 이상,
그리고 숫자 하나

010-9999-1234   0 + "10-9999-123" + 4   가림
2026-01-02      2 + "026-01-0"    + 2   가림!
12 Oak Street   1, 2 다음이 글자       안 맞음

로그 여섯 줄           가림  망침  놓침
이메일 2, 전화번호 2   4
날짜 2                       2
이름 1, 주소 1                     2
```

[![로그 줄이 지나가면서 가린 것과 망친 것과 놓친 것을 세는 막대 영상](../assets/clip.gif)](../assets/clip.mp4)

*파란색은 제대로 가린 것(Hidden), 주황색은 해가 없는 글을 망친 것(Damaged), 회색은 놓친 개인 정보(Missed)의 개수입니다.*

![로그 줄이 가려지거나 망가지거나 놓쳐지는 흐름](../assets/diagram-redaction-outcomes.gif)

*초록색 결과만 맞습니다. 빨간색은 망가진 날짜(Damaged)나 놓친 이름과 주소(Missed)입니다.*

![모델 파일을 두 가지로 불러오는 흐름](../assets/diagram-model-file.gif)

*일반 loader는 파일의 코드를 실행합니다(빨간색). safe loader(파란색)는 코드를 거절하고 숫자만 통과시킵니다(초록색).*

![가린 것과 망친 것과 놓친 것의 개수](../assets/fig-redaction-score.gif)

*파란색은 맞게 가린 것(Hidden correctly)입니다. 주황색은 해가 없는 글을 망친 것(Harmless text damaged)이고 회색은 놓친 개인 정보(Personal data missed)입니다.*

<details><summary>The math (optional)</summary>

전역(global)은 `print`처럼 pickle 파일이 이름으로 가리키는 함수나 클래스입니다. `safe_loads`는 파일이 처음 가리키는 전역에서 오류를 냅니다. 레슨의 blob은 `print`를 가리키므로 아무것도 실행되기 전에 오류가 납니다. 평범한 리스트와 숫자는 전역을 가리키지 않으므로 불러와집니다.

</details>

## 만들기

`redact`는 일치한 부분을 라벨로 바꿉니다. `score`는 패턴이 가린 것과 실제 개인 정보를 비교합니다.

```python
PATTERNS = {"EMAIL": r"[\w.+-]+@[\w-]+\.[\w.-]+", "PHONE": r"\+?\d[\d\s().-]{7,}\d"}

# redact("Reach bob@mail.org") -> "Reach [EMAIL]"
# redact("Order 12 shipped on 2026-01-02") -> "Order 12 shipped on [PHONE]"
def redact(text):
    for label, pat in PATTERNS.items():
        text = re.sub(pat, f"[{label}]", text)
    return text

class _NoGlobals(pickle.Unpickler):
    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"global refused: {module}.{name}")

# safe_loads(pickle.dumps({"w": [0.1, 0.2]})) -> {"w": [0.1, 0.2]}
# safe_loads(evil_blob()) -> UnpicklingError: global refused: builtins.print
def safe_loads(blob):
    return _NoGlobals(io.BytesIO(blob)).load()
```

`Evil.__reduce__`는 `print`를 돌려주므로 `pickle.loads`는 아무도 시키지 않은 메시지를 출력합니다. `safe_loads`는 이를 거절합니다.

```bash
cd ai-engineering-in-motion
python3 -m pytest phases/17-ai-security-and-governance/02-privacy-and-model-security -q
python3 phases/17-ai-security-and-governance/02-privacy-and-model-security/code/main.py
```

## 실제 도구로 보기

Presidio는 패턴 위에 이름을 알아보는 recognizer를 더합니다. Python 문서는 믿을 수 없는 데이터를 unpickle하지 말라고 경고하고 safetensors는 코드 없이 tensor를 저장합니다.

Sources: [Presidio](https://microsoft.github.io/presidio/),
[pickle warning](https://docs.python.org/3/library/pickle.html),
[safetensors](https://huggingface.co/docs/safetensors/index),
[European Data Protection Board](https://www.edpb.europa.eu/).

## 결과물

`outputs/skill-privacy-and-model-file-check.md`는 로그 redactor와 내려받은 모델을 믿기 전에 점검합니다.

## 연습 문제

1. 전화번호 패턴은 `12345678`을 가립니까? `123456789`는 가립니까?
2. `code/main.py`에서 `"PHONE": r"\+?\d[`를 `"PHONE": r"(?<!\d)(?!\d{4}-\d\d-\d\d)\+?\d[`로 바꾸세요. 새로 넣은 부분은 "숫자 중간이나 날짜에서 시작하지 말라"는 뜻입니다. `false_hits`는 어떻게 됩니까?
3. pickle 파일의 hash가 내려받은 페이지에 적힌 hash와 같습니다. 불러와도 안전합니까?

<details><summary>정답</summary>

1. 앞의 것은 첫 숫자와 끝 숫자 사이가 6개뿐이라 가리지 않습니다. 뒤의 것은 7개라서 가립니다.
2. 2에서 0으로 줄고 `caught`는 4 그대로입니다. 이름과 주소는 여전히 놓칩니다.
3. 아닙니다. hash는 같은 파일이라는 것만 보여 주고 해가 없다는 것은 보여 주지 않습니다. safetensors가 낫습니다.

사이트 미션: `caught`가 4에서 5가 됩니다. 카드 번호가 전화번호 패턴에 맞아서 가려지지만 라벨은 `[PHONE]`입니다. 이유가 틀렸는데 결과만 맞은 것입니다.

</details>
