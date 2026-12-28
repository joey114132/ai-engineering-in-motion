# Git and the Shell

> See why git can notice any change to history, and chain small shell tools with pipes.

**Type:** Build   **Prerequisites:** a little Python   **Time:** ~15 minutes

![Cover illustration for Git and the Shell](../assets/cover.jpg)

*AI-generated illustration (Z-Image Turbo)*

## In Plain Words

Git works like a notebook where every page is stamped with a fingerprint of its contents and of the page before it. Change an old page secretly and its fingerprint changes, so the next page no longer matches, and the mismatch runs to the end.

The shell lets you chain small tools. Each one prints text, and the next one reads that text.

## Key Terms

- **Commit**: a saved snapshot of your files, plus a pointer to the commit before it.
- **Hash**: a fixed-length fingerprint computed from content. Any change to the content gives a different one.
- **Branch**: a movable label that points to one commit.
- **Shell**: the program where you type commands, such as bash.
- **Pipe**: a link that sends one command's output to the next command as its input.

## The Problem

Last month's model beat today's, and nobody remembers what changed. How can a project keep every version and prove none was altered?

## The Concept

You need a history nobody can quietly rewrite.

[![Commit ids all changing after the first commit is edited](../assets/clip.gif)](../assets/clip.mp4)

*Edit the first message: all four blue ids turn orange.*

An id covers files, message and parent id, so one edit travels down:

```text
edit a file in commit 1 of 3
            before      after
1 init      f2246f5  -> 81be683
2 add data  3b4830b  -> 13102b1
3 tune      143a16c  -> a388f52
```

![Where a change travels in git](../assets/diagram-git-places.gif)

*You edit (yellow), stage with add (purple) and seal with commit (green).*

![Three shell tools joined by pipes](../assets/diagram-shell-pipe.gif)

*`uniq` (green) merges only neighbours, so `sort` (purple) comes first.*

```text
grep ERROR   sort         uniq -c
ERROR a      ERROR a      2 ERROR a
ERROR b      ERROR a      1 ERROR b
ERROR a      ERROR b
```

![Hash bits changed by editing one character](../assets/fig-hash-bits.gif)

*Editing one character flips about half (dashed line) of the 160 hash bits.*

<details><summary>The math (optional)</summary>

A file's id is the SHA-1 of the text `blob <size>`, a zero byte, and the file. For `hello` plus a newline that is `ce013625030ba8dba906f756967f9e9ca394464a`, which `git hash-object` also prints. SHA-1 has 160 bits, and a good hash flips about half of them, around 80, when one character changes.

A commit's id covers its files and its parent's id. Editing commit 1 of 4 therefore changes all 4 ids, while editing only the last changes 1.

</details>

## Build It

Type commands in Terminal (macOS, Linux) or Git Bash (Windows), after installing [git](https://git-scm.com/downloads).

The same file in two commits is stored once, since its id matches.

```python
def blob_id(data: bytes) -> str:  # b"hello\n" (raw file content) -> "ce013625...", 40 letters and digits
    # header "blob <length>" + a zero byte (\0) + the content; %d becomes the length
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()  # the fingerprint
```

`Repo.commit`, `log`, `checkout` and `diff` build on it, and `uniq_count` does what `sort | uniq -c` does. Our commit text is simplified, so only the file ids match git.

`replay` commits a list of (files, message) pairs:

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

Now try git and a pipe:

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

## Use It

Real git has `git log`, `git diff` and `git checkout`.

Sources: [Pro Git](https://git-scm.com/book/en/v2),
[The Linux Command Line](https://linuxcommand.org/tlcl.php).

## Ship It

`outputs/skill-safe-git-workflow.md` checks a change before it is committed and finds the commit that broke something.

## Exercises

1. A project has 5 commits. You edit the message of the third. How many ids change?
2. The lines `b a b a a` go into `uniq -c`, first as they are, then after `sort`. What comes out?
3. In `~/demo`, join `sort run.log`, `uniq -c`, `sort -rn` (big counts first) and `head -1` (keep one line). What does it print?

<details><summary>Answers</summary>

1. 3: the third, the fourth and the fifth.
2. As they are: 1 b, 1 a, 1 b, 2 a. After `sort`: 3 a, 2 b.
3. `2 ERROR a`, from `sort run.log | uniq -c | sort -rn | head -1`.

Site mission: one. `143a16c` becomes `5c10a11`, since no later commit is built on it.

</details>
