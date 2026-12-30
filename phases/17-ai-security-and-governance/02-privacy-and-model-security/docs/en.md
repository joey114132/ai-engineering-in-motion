# Privacy and Model Security

> See what a pattern-based redactor catches, what it damages, and why a model file can run code.

**Type:** Build   **Prerequisites:** Python basics   **Time:** ~15 minutes

![Cover illustration for Privacy and Model Security](../assets/cover.jpg)

*AI-generated illustration (Z-Image Turbo)*

## In Plain Words

Privacy tools hide personal data before text is stored. A marker pen that blacks out anything shaped like a phone number also blacks out a date, and it skips a name written in plain words.

A downloaded model file can be like a parcel that follows the note inside when you open it. A file that holds only numbers has no note to follow.

## Key Terms

- **Personal data**: information that can identify a person, such as a name, an email or a phone number.
- **Redaction**: replacing personal data in text with a label before the text is logged or sent on.
- **Pickle**: Python's file format for saving objects. Loading one can run code stored inside it.
- **Safe loader**: a loader that refuses every code reference in the file, so only plain data comes through.
- **Supply chain**: everything you download and trust, such as model files and datasets, before your own code runs.

## The Problem

Your support bot logs every chat. You must hide emails and phone numbers first. Separately, you download a model from a public hub. How far does a simple pattern get you, and what does opening that file really do?

## The Concept

Patterns see shapes, not meaning, and a file format can carry code, so check both before you trust them.

```text
the phone pattern, in words:
a digit, 7 or more digits, spaces or dashes,
then a digit

010-9999-1234  0 + "10-9999-123" + 4   hidden
2026-01-02     2 + "026-01-0"    + 2   hidden!
12 Oak Street  1, 2, then a letter    no match

six log lines        hidden  damaged  missed
2 emails, 2 phones   4
2 dates                      2
1 name, 1 address                     2
```

[![Bars count hidden, damaged and missed items as log lines pass](../assets/clip.gif)](../assets/clip.mp4)

*Blue counts items hidden correctly, orange harmless text damaged, and gray personal data missed.*

![A log line ends up hidden, damaged or missed](../assets/diagram-redaction-outcomes.gif)

*Only the green result is right. Red marks a damaged date, or a missed name or address.*

![A model file loaded two ways](../assets/diagram-model-file.gif)

*A plain loader runs the file's code (red). A safe loader (blue) refuses it and lets numbers through (green).*

![Counts of hidden, damaged and missed items](../assets/fig-redaction-score.gif)

*Blue is right. Orange is harmless text damaged, gray personal data missed.*

<details><summary>The math (optional)</summary>

A global is a function or class that a pickle file names, such as `print`. `safe_loads` raises on the first global the file names. The blob in the lesson names `print`, so it raises before anything runs. Plain lists and numbers name no global and load.

</details>

## Build It

`redact` swaps each match for a label. `score` compares what the patterns hid with what is really personal.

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

`Evil.__reduce__` returns `print`, so `pickle.loads` prints a message nobody asked for. `safe_loads` refuses it.

```bash
cd ai-engineering-in-motion
python3 -m pytest phases/17-ai-security-and-governance/02-privacy-and-model-security -q
python3 phases/17-ai-security-and-governance/02-privacy-and-model-security/code/main.py
```

## Use It

Presidio adds name-aware recognizers on top of patterns. Python's docs warn never to unpickle untrusted data, and safetensors stores tensors without code.

Sources: [Presidio](https://microsoft.github.io/presidio/),
[pickle warning](https://docs.python.org/3/library/pickle.html),
[safetensors](https://huggingface.co/docs/safetensors/index),
[European Data Protection Board](https://www.edpb.europa.eu/).

## Ship It

`outputs/skill-privacy-and-model-file-check.md` checks a log redactor and a model download before you trust them.

## Exercises

1. Does the phone pattern hide `12345678`, and does it hide `123456789`?
2. In `code/main.py`, change `"PHONE": r"\+?\d[` to `"PHONE": r"(?<!\d)(?!\d{4}-\d\d-\d\d)\+?\d[`. The new part says "do not start inside a number or at a date". What happens to `false_hits`?
3. A pickle file matches the hash on its download page. Is it safe to load?

<details><summary>Answers</summary>

1. Not the first: between its first and last digit there are only 6. The second has 7, so it is hidden.
2. It falls from 2 to 0, and `caught` stays 4. The name and the address are still missed.
3. No. The hash shows it is the same file, not that the file is harmless. Prefer safetensors.

Site mission: `caught` goes from 4 to 5. The card number fits the phone pattern, so it is hidden, but as `[PHONE]`. Right for the wrong reason.

</details>
