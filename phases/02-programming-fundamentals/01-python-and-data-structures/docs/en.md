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

AI data jobs count, rank and look things up. The right structure keeps them fast.

[![Word bars growing and trading places as words arrive](../assets/clip.gif)](../assets/clip.mp4)

*A word that overtakes another takes its row.*

![Words flow through a dict and a heap to the top 3](../assets/diagram-words-to-top-k.gif)

*A dict counts, then a heap of size 3 keeps the winners.*

![A list scan against a dict lookup](../assets/diagram-list-vs-dict.gif)

*A list may check every item. A dict jumps to the slot.*

![Steps to find one item as data grows](../assets/fig-list-vs-dict.gif)

*Only the list search grows with the data.*

<details><summary>The math (optional)</summary>

The text has 24 words and 11 different ones. The top 3 are the 8, model 3 and text 3. Model comes before text because ties go to the earlier word in the alphabet.

A list holding 1000 items needs up to 1000 comparisons, and a dict needs 1 lookup on average. In a heap stored in a list, the parent of slot `i` is slot `(i - 1) // 2`, and an item moves up or down at most the height of the tree. Keeping only k entries costs about `n log k` for n distinct words.

</details>

## Build It

`Entry` is a frozen dataclass: a word and its count.
The smaller count is weaker. On ties, the alphabetically earlier word wins.

```python
TEXT = ("the model reads the text and the model writes the text then the user reads "
        "the answer and the model learns from the text")
print("top 3:", top_k(TEXT.split(), 3))  # the mission changes this 3
# top 3: [('the', 8), ('model', 3), ('text', 3)]
```

The heap swaps an added item up while it is smaller than its parent. The children of slot `i` are slots `2i+1` and `2i+2`, so slot 1 has children 3 and 4.

```python
def push(self, x):
    a = self.a
    a.append(x)
    i = len(a) - 1
    while i and a[i] < a[(i - 1) // 2]:
        a[i], a[(i - 1) // 2] = a[(i - 1) // 2], a[i]
        i = (i - 1) // 2
```

`top_k` pops the weakest whenever the heap exceeds k.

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

1. Add a second `top_k` call with k equal to 1 and say which word it returns.
2. Make `Entry` rank ties by the later alphabet word instead, and see which of model and text wins.
3. In `code/main.py`, build `counts = count_words([f"w{i}" for i in range(100_000)])`. Then use `timeit` to compare `scan_steps(list(counts.items()), "w99999")`, which checks a list pair by pair, with `"w99999" in counts`.
