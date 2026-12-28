# Git과 셸 (Git and the Shell)

> git이 지난 기록이 바뀌면 바로 알아차리는 이유를 보고 작은 셸 도구를 pipe로 잇는 법을 익힙니다.

**유형:** 만들기   **선수 지식:** Python 조금   **시간:** 약 15분

![Git과 셸 (Git and the Shell) 표지 그림](../assets/cover.jpg)

*AI로 만든 그림 (Z-Image Turbo)*

## 쉽게 말하면

git은 모든 쪽에 그 쪽의 내용과 바로 앞쪽의 지문을 찍어 두는 공책과 같아요. 옛날 쪽을 몰래 고치면 그 쪽의 지문이 바뀌어서 다음 쪽과 맞지 않게 되고 어긋남이 끝까지 이어져요.

셸도 비슷하게 작은 도구를 이어서 써요. 한 도구가 글자를 내보내면 다음 도구가 그 글자를 읽어요.

## 핵심 용어

- **Commit**: 그때의 파일을 통째로 저장한 것입니다. 바로 앞 commit이 무엇인지도 함께 적혀 있습니다.
- **Hash**: 내용으로 계산한 고정 길이의 지문입니다. 내용이 조금만 달라도 다른 값이 나옵니다.
- **Branch**: 한 commit을 가리키며 옮길 수 있는 이름표입니다.
- **Shell**: bash처럼 명령을 입력하는 프로그램입니다.
- **Pipe**: 한 명령의 출력을 다음 명령의 입력으로 보내는 연결입니다.

## 문제

지난달에 학습시킨 모델이 오늘 것보다 결과가 좋았는데 무엇이 바뀌었는지 아무도 기억하지 못합니다. 프로젝트가 모든 버전을 남기고 옛 버전을 아무도 몰래 고치지 않았다는 것을 어떻게 보일 수 있을까요?

## 개념

AI 작업은 코드와 데이터와 설정이 계속 바뀌므로 몰래 고쳐 쓸 수 없는 역사가 필요합니다.

[![첫 commit을 고치자 모든 commit id가 바뀌는 영상](../assets/clip.gif)](../assets/clip.mp4)

*파란 상자는 그대로인 commit이고 주황 상자는 id가 바뀐 commit입니다. 첫 메시지를 고치면 네 개가 모두 주황으로 바뀝니다. HEAD는 지금 보고 있는 commit입니다.*

id는 파일과 메시지와 부모의 id로 만듭니다. 그래서 하나를 고치면 뒤의 id가 차례로 모두 바뀝니다.

```text
commit 3개 중 1번의 파일을 고침
            전          후
1 init      f2246f5  -> 81be683
2 add data  3b4830b  -> 13102b1
3 tune      143a16c  -> a388f52
```

![git에서 변경이 지나가는 자리](../assets/diagram-git-places.gif)

*작업 폴더(Working folder, 노랑)에서 고치고 git add로 올려 두고(Staging, 보라) git commit으로 저장소에 봉합니다(Repository, 초록).*

![pipe로 이은 셸 도구 세 개](../assets/diagram-shell-pipe.gif)

*`grep`(파랑)이 맞는 줄만 남깁니다. `uniq`(초록)는 붙어 있는 같은 줄만 합치므로 `sort`(보라)를 먼저 합니다.*

```text
grep ERROR   sort         uniq -c
ERROR a      ERROR a      2 ERROR a
ERROR b      ERROR a      1 ERROR b
ERROR a      ERROR b
```

![글자 하나를 고칠 때 바뀌는 해시 비트](../assets/fig-hash-bits.gif)

*막대 하나가 글자 하나를 고친 결과이고 점선은 절반인 80(half of 160 bits)입니다. 0 또는 1인 칸 160개(160비트) 중 절반쯤이 뒤집힙니다.*

<details><summary>The math (optional)</summary>

파일의 id는 `blob <크기>`라는 글자와 0 바이트와 파일을 이어 붙인 것의 SHA-1입니다. `hello`와 줄바꿈이면 `ce013625030ba8dba906f756967f9e9ca394464a`이고 `git hash-object`도 같은 값을 냅니다. SHA-1은 160비트이고 좋은 해시는 글자 하나가 바뀔 때 그 절반인 80비트쯤을 뒤집습니다.

commit의 id에는 파일들과 부모의 id가 들어갑니다. 그래서 네 개 중 첫 commit을 고치면 id 4개가 모두 바뀌고 마지막만 고치면 1개만 바뀝니다.

</details>

## 만들기

명령은 [git](https://git-scm.com/downloads)을 설치한 뒤 Terminal(macOS, Linux)이나 Git Bash(Windows)에 입력합니다.

같은 파일이 두 commit에 있어도 id가 같으므로 한 번만 저장됩니다.

```python
def blob_id(data: bytes) -> str:  # b"hello\n" (raw file content) -> "ce013625...", 40 letters and digits
    # header "blob <length>" + a zero byte (\0) + the content; %d becomes the length
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()  # the fingerprint
```

`Repo.commit`, `log`, `checkout`, `diff`는 이 함수를 바탕으로 만들고 `uniq_count`는 `sort | uniq -c`가 하는 일을 합니다. 여기의 commit 글은 단순화한 것이라 파일 id만 git과 같습니다.

`replay`는 (파일, 메시지) 쌍의 list를 차례로 commit합니다.

```python
h = [({"a.txt": "v1\n"}, "init"),
     ({"a.txt": "v1\n", "b.txt": "data\n"}, "add data"),
     ({"a.txt": "v2\n", "b.txt": "data\n"}, "tune")]
print([i[:7] for i in replay(h)])  # ['f2246f5', '3b4830b', '143a16c']
```

```bash
cd ai-engineering-roadmap-guide
python3 -m pytest phases/02-programming-fundamentals/03-git-and-the-shell -q
python3 phases/02-programming-fundamentals/03-git-and-the-shell/code/main.py  # hello blob: ce013625030ba8dba906f756967f9e9ca394464a
```

이제 진짜 git과 pipe를 써 보세요.

```bash
mkdir -p ~/demo && cd ~/demo     # a new practice folder
pwd                             # shows the folder you are in
git init                        # start a history here
git config user.name "You"      # name and email for this folder only
git config user.email "you@example.com"
echo hello > notes.txt          # make a file
ls                              # list the files
git add notes.txt               # stage it
git commit -m "first note"      # seal it
git log --oneline               # show the history: a short id, the branch, the message
git hash-object notes.txt       # ce013625030ba8dba906f756967f9e9ca394464a, as in main.py
printf "ERROR a\nok\nERROR b\nERROR a\n" > run.log   # a small log
grep ERROR run.log | sort | uniq -c                    # 2 ERROR a, 1 ERROR b
```

## 실제 도구로 보기

진짜 git에는 `git log`와 `git diff`와 `git checkout`이 있습니다.

Sources: [Pro Git](https://git-scm.com/book/en/v2),
[The Linux Command Line](https://linuxcommand.org/tlcl.php).

## 결과물

`outputs/skill-safe-git-workflow.md`는 commit하기 전에 변경을 점검하고 무언가를 망가뜨린 commit을 찾아 줍니다.

## 연습 문제

1. commit이 5개인 프로젝트에서 세 번째 commit의 메시지를 고쳤습니다. id는 몇 개 바뀔까요?
2. 줄 `b a b a a`를 `uniq -c`에 그대로 넣을 때와 `sort`를 거쳐 넣을 때 각각 무엇이 나올까요?
3. `~/demo`에서 `sort run.log`, `uniq -c`, `sort -rn`(큰 개수부터), `head -1`(한 줄만)을 차례로 이어 보세요. 무엇이 출력되나요?

<details><summary>정답</summary>

1. 3개입니다. 세 번째, 네 번째, 다섯 번째 id가 바뀝니다.
2. 그대로 넣으면 1 b, 1 a, 1 b, 2 a이고 `sort` 뒤에 넣으면 3 a, 2 b입니다.
3. `sort run.log | uniq -c | sort -rn | head -1`이 `2 ERROR a`를 출력합니다.

사이트 미션: 1개입니다. `143a16c`가 `5c10a11`로 바뀝니다. 이 commit 위에 만든 commit이 없어서 나머지는 그대로입니다.

</details>
