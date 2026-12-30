# A Coding Assistant

> Build a fix loop that edits only a copy of a task folder, runs one fixed test command, and stops when the tests pass.

**Type:** Build   **Prerequisites:** 18/02 A Knowledge Assistant   **Time:** ~15 minutes

![Cover illustration for A Coding Assistant](../assets/cover.jpg)

*AI-generated illustration (Z-Image Turbo)*

## In Plain Words

A coding assistant is a helper you lock in a small room with one broken program. It may do two things: change the program and press a test button. If the lights go green it stops. If not, it tries again, up to three times. It cannot open the door to the rest of the house, and it cannot choose a different button.

## Key Terms

- **Tool**: a function the app lets the model call, such as reading or writing a file.
- **Sandbox**: a folder copy the model may touch, with every other path refused.
- **Test command**: the one fixed command that checks the code, chosen by the app.
- **Timeout**: a time limit after which a running command is stopped.
- **pass@k**: the share of tasks solved within k attempts.

## The Problem

Six small functions each have a bug and one test. How do you let a model fix them without letting it touch your other files, run anything it likes, or loop forever?

## The Concept

The model only proposes text. Your code decides where it can write, what runs and when to stop.

```text
task        try 1  try 2  try 3
add         pass
is_even     fail   pass
clamp       fail   fail   pass
first_word  pass
vowels      pass
median      fail   fail   fail

solved within 1 try     3 / 6 = 0.50
solved within 2 tries   4 / 6 = 0.67
solved within 3 tries   5 / 6 = 0.83

task folder: /tmp/task
"solution.py" is /tmp/task/solution.py
              inside, allowed
"../evil.txt" is /tmp/evil.txt
              outside, refused
```

[![Attempt cells open one by one, failures orange and passes blue](../assets/clip.gif)](../assets/clip.mp4)

*Each row is one bug. Orange attempts fail, blue ones pass, and gray ones are not needed.*

![The fix loop with at most three attempts](../assets/diagram-fix-loop.gif)

*The model (purple) only writes code. Your command (blue) decides: stop (green) or try again (red).*

![Every path is resolved and checked first](../assets/diagram-path-check.gif)

*Inside the folder is allowed (green). Outside is refused (red).*

![Attempts used per task](../assets/fig-attempts-per-task.gif)

*Blue tasks pass. `median` (orange) fails all three attempts.*

<details><summary>The math (optional)</summary>

pass@k = tasks solved within k attempts / all tasks. Here pass@1 is 0.50 and pass@3 is 0.83.

The stand-in model replays scripted patches, so these numbers are fixed. With a real model they vary from run to run, so run each task several times.

</details>

## Build It

Resolve every path, refuse any that leaves the folder, and run tests with a fixed command and a timeout.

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

The `-B` flag matters. Two patches of equal size written within one second can reuse a cached `.pyc` and run the old code.

```bash
cd ai-engineering-in-motion
python3 -m pytest phases/18-real-world-ai-projects/03-a-coding-assistant -q
python3 phases/18-real-world-ai-projects/03-a-coding-assistant/code/main.py
```

## Use It

Real assistants add tools such as search and run, and a real model chooses the patch. Keep three limits: a folder copy, a fixed test command and an attempt cap.

Sources: [Claude tool use](https://docs.claude.com/en/docs/agents-and-tools/tool-use/overview),
[Python pathlib](https://docs.python.org/3/library/pathlib.html),
[SWE-bench](https://arxiv.org/abs/2310.06770).

## Ship It

`outputs/skill-coding-assistant-check.md` reviews a coding loop for its sandbox, fixed command, timeout and attempt cap.

## Exercises

1. Five tasks pass on attempts 1, 2, 2, 3 and never. What are pass@1, pass@2 and pass@3?
2. The folder is `/tmp/task`. Is `a/../solution.py` allowed? Is `a/../../evil.txt`?
3. In `main.py`, find `["def add(a, b):` and put `("../evil.txt", "x"), ` right after its `[`. What does `add` print now?

<details><summary>Answers</summary>

1. 1 / 5 = 0.20, 3 / 5 = 0.60 and 4 / 5 = 0.80.
2. The first is allowed, because it is `/tmp/task/solution.py`. The second is `/tmp/evil.txt`, so it is refused.
3. `[False, True]`. The refused write costs one attempt, and the loop goes on.

Site mission: pass@3 can drop from 5 to 4 or 3, and it can change between runs. When two equal-size patches land in the same second, Python runs the old cached code.

</details>
