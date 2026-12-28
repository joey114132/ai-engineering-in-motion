# Python and Data Structures

> Count what matters in a pile of data with a dict, a heap and a small class, and see why the structure sets the speed.

**Type:** Build   **Prerequisites:** basic Python (variables, functions, loops)   **Time:** ~15 minutes

![Cover illustration for Python and Data Structures](../assets/cover.jpg)

*AI-generated illustration (Z-Image Turbo)*

## In Plain Words

A dict finds an item by its key in one jump, like a coat-check desk that hands over your coat for a ticket. A list is the rack: you pass every hanger until a tag matches.

So counting words with a dict stays quick as the text grows. A heap then keeps only the best few counts, and the weakest of them is the next to leave.

## Key Terms

- **List**: items stored in order. Finding one means checking them one by one.
- **Dict**: a table from keys to values. Finding a key takes about one step, however big it gets.
- **Heap**: a list arranged so the smallest item is always first. Adding or removing one is fast.
- **Dataclass**: a Python class for a bundle of named fields, with the setup code written for you.
- **Big-O**: how the number of steps grows as the data grows. Constant means it does not.

## The Problem

A model's training text has millions of words, and you want the most common few. Sorting every count wastes effort on words you never keep. What do you need instead?

## The Concept

Our text:

```text
the model reads the text and
the model writes the text then
the user reads the answer and
the model learns from the text
```

[![Word bars growing and trading places as words arrive](../assets/clip.gif)](../assets/clip.mp4)

*Orange is newest. Overtaking another takes its row.*

A dict works out a key's slot from the key itself, so it goes straight there.

![A list scan against a dict lookup](../assets/diagram-list-vs-dict.gif)

*Among 1,000 words, a list (red) may need 1,000 checks, a dict (green) about 1.*

![Steps to find one item as data grows](../assets/fig-list-vs-dict.gif)

*Only the list search (orange) grows with the data.*

Next, keep the best 3. The weakest sits on top and leaves when a fourth arrives.

```text
heap: the 8, model 3, reads 2
text 3 comes in -> reads 2 leaves
and 2 comes in  -> and 2 leaves
the rest have 1 and leave too

top 3: the 8, model 3, text 3
```

Ties go to the earlier word in the alphabet, so model beats text.

![Words flow through a dict and a heap to the top 3](../assets/diagram-words-to-top-k.gif)

*A dict counts, a heap of 3 keeps the best (purple): the top 3 (green).*

A heap's one rule: no item is smaller than its parent. Slots count from 0. Slot `i` has children `2i+1` and `2i+2`.

```text
slot:  0  1  2  3  4
item:  1  3  2  7  5
slot 0 has children 1 and 2
slot 1 has children 3 and 4
```

<details><summary>The math (optional)</summary>

An item moves up or down at most the height of the tree, about `log n` steps for n items. Keeping k of n different words costs about `n log k`, against `n log n` for sorting them all.

</details>

## Build It

```python
def count_words(words):  # ["a", "b", "a"] -> {"a": 2, "b": 1}
    counts = {}  # an empty dict
    for w in words:
        counts[w.lower()] = counts.get(w.lower(), 0) + 1  # 0 if the word is new
    return counts

def push(self, x):  # inside class Heap; self.a is the list: push 1 into [2, 3] -> [1, 3, 2]
    a = self.a
    a.append(x)
    i = len(a) - 1
    while i and a[i] < a[(i - 1) // 2]:  # swap up while smaller than the parent
        a[i], a[(i - 1) // 2] = a[(i - 1) // 2], a[i]
        i = (i - 1) // 2

print("top 3:", top_k(TEXT.split(), 3))  # top 3: [('the', 8), ('model', 3), ('text', 3)]
```

`Entry` is a frozen dataclass holding a word and its count. `top_k` pushes entries and pops the weakest.

```bash
cd ai-engineering-roadmap-guide
python3 -m pytest phases/02-programming-fundamentals/01-python-and-data-structures -q
python3 phases/02-programming-fundamentals/01-python-and-data-structures/code/main.py
```

## Use It

Compare `Heap` with `heapq.heappush` and `top_k` with `collections.Counter.most_common`.

Sources: [The Python Tutorial](https://docs.python.org/3/tutorial/),
[heapq](https://docs.python.org/3/library/heapq.html).

## Ship It

`outputs/skill-pick-a-structure.md` picks a list, dict, set or heap for a job.

## Exercises

1. By hand, find the top 2 of `b a c a b a d c`.
2. By hand, add 0 to the heap `1 3 2 7 5`. Where does it end up?
3. Add this at the end of `code/main.py` and run it. How do the times compare?

```python
import timeit
counts = count_words([f"w{i}" for i in range(100_000)])  # w0, w1, ... w99999
pairs = list(counts.items())
print("list", timeit.timeit(lambda: scan_steps(pairs, "w99999"), number=100))
print("dict", timeit.timeit(lambda: "w99999" in counts, number=100))
```

<details><summary>Answers</summary>

1. a (3 times), then b. b and c tie at 2, and b comes first.
2. On top. It starts in slot 5, then swaps with 2 and with 1, giving 0 3 1 7 5 2.
3. The dict is many thousands of times faster. Exact times depend on your computer.

Site mission: "and" and "reads" join, with 2 each.

</details>
