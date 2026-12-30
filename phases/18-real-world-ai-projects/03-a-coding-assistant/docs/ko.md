# 코딩 도우미 (A Coding Assistant)

> 과제 폴더의 복사본만 고치고 정해진 테스트 명령 하나만 돌리며 테스트가 통과하면 멈추는 수정 루프를 만듭니다.

**유형:** 만들기   **선수 지식:** 18/02 지식 도우미   **시간:** 약 15분

![코딩 도우미 (A Coding Assistant) 표지 그림](../assets/cover.jpg)

*AI로 만든 그림 (Z-Image Turbo)*

## 쉽게 말하면

코딩 도우미는 고장 난 프로그램 하나와 함께 작은 방에 가둔 조수예요. 할 수 있는 일은 프로그램 고치기와 테스트 버튼 누르기 두 가지예요. 불이 초록색이 되면 멈추고 아니면 최대 세 번까지 다시 해요. 집의 다른 곳으로 가는 문은 열 수 없고 다른 버튼을 고를 수도 없어요.

## 핵심 용어

- **Tool**: 파일 읽기나 쓰기처럼 앱이 모델에게 호출하도록 허락한 함수입니다.
- **Sandbox**: 모델이 만질 수 있는 폴더 복사본이고 그 밖의 경로는 모두 거절합니다.
- **Test command**: 앱이 정한 코드 검사용 명령 하나입니다.
- **Timeout**: 실행 중인 명령을 멈추게 하는 시간 제한입니다.
- **pass@k**: k번 안에 해결한 과제의 비율입니다.

## 문제

작은 함수 여섯 개에 각각 버그가 하나 있고 테스트가 하나씩 있습니다. 모델이 다른 파일을 건드리거나 마음대로 실행하거나 끝없이 돌지 못하게 하면서 고치게 하려면 어떻게 해야 할까요?

## 개념

모델은 글을 제안할 뿐입니다. 어디에 쓸 수 있는지와 무엇을 실행하는지와 언제 멈추는지는 내 코드가 정합니다.

```text
과제        1번째  2번째  3번째
add         통과
is_even     실패   통과
clamp       실패   실패   통과
first_word  통과
vowels      통과
median      실패   실패   실패

1번 안에 해결   3 / 6 = 0.50
2번 안에 해결   4 / 6 = 0.67
3번 안에 해결   5 / 6 = 0.83

과제 폴더: /tmp/task
"solution.py" = /tmp/task/solution.py
              폴더 안이므로 허락
"../evil.txt" = /tmp/evil.txt
              폴더 밖이므로 거절
```

[![시도 칸이 하나씩 열리고 실패는 주황 통과는 파랑으로 바뀌는 영상](../assets/clip.gif)](../assets/clip.mp4)

*한 줄이 버그 하나입니다. 주황색은 실패(fail)한 시도이고 파란색은 통과(pass)한 시도이고 회색은 쓰지 않은 시도입니다.*

![시도가 세 번까지인 수정 루프](../assets/diagram-fix-loop.gif)

*모델(보라색)은 코드만 씁니다. 내가 정한 명령(Fixed command, 파란색)이 멈출지(초록색) 다시 할지(빨간색) 정합니다.*

![모든 경로를 먼저 풀어서 검사하는 흐름](../assets/diagram-path-check.gif)

*폴더 안(inside)은 허락하고(초록색) 폴더 밖(outside)은 거절합니다(빨간색).*

![과제별 사용한 시도 횟수](../assets/fig-attempts-per-task.gif)

*파란색 과제는 통과합니다. 주황색인 `median`은 세 번을 다 쓰고도 실패합니다(failed).*

<details><summary>The math (optional)</summary>

pass@k = k번 안에 해결한 과제 / 전체 과제입니다. 여기서 pass@1은 0.50이고 pass@3은 0.83입니다.

가짜 모델은 정해진 패치를 되풀이하므로 이 값은 늘 같습니다. 진짜 모델에서는 실행할 때마다 달라지므로 과제마다 여러 번 돌려야 합니다.

</details>

## 만들기

모든 경로를 풀어서 폴더 밖으로 나가는 것은 거절하고 정해진 명령과 timeout으로 테스트를 돌립니다.

```python
# folder /tmp/task: path("solution.py") -> /tmp/task/solution.py
#                   path("../evil.txt") -> PermissionError
def path(self, rel):
    p = (self.root / rel).resolve()
    if not p.is_relative_to(self.root):
        raise PermissionError(f"path leaves the task folder: {rel}")
    return p

# fixed code -> (True, "1 passed ..."),  a patch that hangs -> (False, "timeout")
def run_tests(root, timeout=30):
    try:
        p = subprocess.run([sys.executable, "-B", "-m", "pytest", "-x", "-q", "-p", "no:cacheprovider"],
                           cwd=root, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return False, "timeout"
    return p.returncode == 0, (p.stdout + p.stderr)[-2000:]  # exit code 0 means all tests passed
```

`-B` 플래그가 중요합니다. 크기가 같은 패치 둘을 1초 안에 쓰면 캐시된 `.pyc`가 재사용되어 옛 코드가 돌 수 있습니다.

```bash
cd ai-engineering-in-motion
python3 -m pytest phases/18-real-world-ai-projects/03-a-coding-assistant -q
python3 phases/18-real-world-ai-projects/03-a-coding-assistant/code/main.py
```

## 실제 도구로 보기

실제 도우미는 검색과 실행 같은 tool을 더하고 진짜 모델이 패치를 고릅니다. 세 가지 제한은 그대로 둡니다. 폴더 복사본과 정해진 테스트 명령과 시도 횟수 상한입니다.

Sources: [Claude tool use](https://docs.claude.com/en/docs/agents-and-tools/tool-use/overview),
[Python pathlib](https://docs.python.org/3/library/pathlib.html),
[SWE-bench](https://arxiv.org/abs/2310.06770).

## 결과물

`outputs/skill-coding-assistant-check.md`는 코딩 루프가 sandbox와 정해진 명령과 timeout과 시도 횟수 상한을 갖췄는지 점검합니다.

## 연습 문제

1. 과제 다섯 개가 1번째, 2번째, 2번째, 3번째 시도에 통과하고 하나는 끝내 통과하지 못합니다. pass@1, pass@2, pass@3은 얼마입니까?
2. 폴더가 `/tmp/task`입니다. `a/../solution.py`는 허락됩니까? `a/../../evil.txt`는 허락됩니까?
3. `main.py`에서 `["def add(a, b):`를 찾아 그 `[` 바로 뒤에 `("../evil.txt", "x"), `를 넣습니다. 이제 `add`는 무엇을 출력합니까?

<details><summary>정답</summary>

1. 1 / 5 = 0.20, 3 / 5 = 0.60, 4 / 5 = 0.80입니다.
2. 첫 번째는 `/tmp/task/solution.py`이므로 허락됩니다. 두 번째는 `/tmp/evil.txt`이므로 거절됩니다.
3. `[False, True]`입니다. 거절된 쓰기가 시도 한 번을 쓰고 루프는 계속됩니다.

사이트 미션: pass@3이 5에서 4나 3으로 떨어질 수 있고 돌릴 때마다 달라질 수 있습니다. 크기가 같은 패치 둘이 같은 1초 안에 쓰이면 Python이 캐시된 옛 코드를 돌리기 때문입니다.

</details>
