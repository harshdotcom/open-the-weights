---
title: Clean it before it learns
lead: "A model copies your mistakes as faithfully as your good work. Seven small checks, all in plain Python, find most of them."
docs: Fine-tuning best practices (OpenAI) | https://developers.openai.com/api/docs/guides/fine-tuning-best-practices.md; LIMA: Less Is More for Alignment | https://arxiv.org/abs/2305.11206
---
::: strip
```fig h=300 alt="Fourteen rows go in. Copies, contradictions, private data, empty and long rows and a test question are taken out. Four rows remain."
const S = [[14, 'rows'], [12, 'two copies out'], [10, 'two that disagree'], [8, 'two with private data'], [6, 'two without an answer'], [5, 'one far too long'], [4, 'one from the test']];
S.forEach(([n, l, bad], i) => { const w = n * 13, y = 14 + i * 40; box(18, y, w, 28, String(n), {fill: i === S.length - 1 ? 'pos' : 'neg', b:true, size:14}); t(18 + w + 12, y + 19, i ? l : 'rows in', {a:'start', size:14, c: i ? 'soft' : 'ink'}); });
```
The example of this lesson, check by check. The bar is what is left. Fourteen rows looked fine in the list.

```fig h=300 alt="Two circles, training and test, that overlap. The overlap is a leak."
ring(132, 128, 96, {c:'neg', sw:2.5}); ring(244, 128, 78, {c:'hot', sw:2.5}); path('M202 62.3A96 96 0 0 1 202 193.7A78 78 0 0 1 202 62.3Z', {fill:'pos'});
t(96, 124, 'training', {b:true}); t(96, 146, 'rows', {b:true}); t(274, 124, 'test', {b:true}); t(274, 146, 'rows', {b:true}); t(197, 134, 'leak', {c:'on', b:true, size:14});
t(180, 258, 'A question in both sets is answered\nfrom memory, and the score lies.', {size:14, c:'soft'});
```
The most expensive mistake, because nothing looks wrong: a leak makes a bad model look good.
:::

## Seven things to look for

1. **Exact copies.** The model gives them more weight than they deserve.
2. **Near copies.** Same row, other spaces, capital letters or a typing mistake.
3. **Contradictions.** One question, two different answers. The model learns to be unsure.
4. **Private data.** Phone numbers, e-mail addresses, card numbers, names of customers. A model can repeat what it was trained on, word for word: see [What can go wrong](@tuning-risks).
5. **Empty or broken answers.** "ok", "see attachment", half a sentence.
6. **Too long.** Rows above the length limit are cut, and the end of the answer is lost. In TRL the limit is `max_length`, 1,024 tokens if you set nothing.
7. **Leaks.** Rows that are also in the test set.

::: predict This export has 14 rows. How many are good?
```python run file=clean.py
import re
from difflib import SequenceMatcher

rows = [("When do you open?", "We open at 9."),
        ("When do you open?", "We open at 9."),
        ("when do you open ?", "We open at 9."),
        ("Do you repair bikes?", "Yes, on weekdays."),
        ("Where is the shop?", "Near the old bridge."),
        ("Is there parking?", "Yes, behind the shop."),
        ("Is there parking?", "No, sorry."),
        ("Can you call me?", "Sure, I call you on 98765 43210."),
        ("Who do I write to?", "Write to asha@example.com please."),
        ("What does a repair cost?", "See attachment"),
        ("Do you sell bells?", ""),
        ("Tell me everything about bikes.", "A bike has wheels. " * 60),
        ("Can I pay by card?", "Yes, by card or in cash."),
        ("Do you lend bikes?", "Yes, for one day.")]
test = ["Can I pay by card?"]

plain = lambda s: re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()
alike = lambda a, b: SequenceMatcher(None, plain(a), plain(b)).ratio()
private = re.compile(r"\d[\d ]{8,}\d|\S+@\S+")

def clean(rows, test, limit=600):
    good, answers = [], {}
    for q, a in rows:                       # all answers for each question
        answers.setdefault(plain(q), set()).add(plain(a))
    for q, a in rows:
        why = ("contradiction" if len(answers[plain(q)]) > 1 else
               "copy" if any(alike(q, g) > 0.9 for g, _ in good) else
               "private data" if private.search(q + " " + a) else
               "empty or useless" if len(a) < 3 or "attachment" in a.lower() else
               "too long" if len(a) > limit else
               "in the test set" if any(alike(q, x) > 0.9 for x in test) else "")
        if why:
            print(f"out: {why:17} {q}")
        else:
            good.append((q, a))
    return good

good = clean(rows, test)
print(len(rows), "rows,", len(good), "good")
```
---
Four. The export was mostly waste, and none of it caused an error message.

Both rows about parking are out, because the program can't know which one is true. A person has to decide, and then one row can come back. The first "copy" line is the second of the two equal rows: one of them stays.
:::

`SequenceMatcher` gives 1 for equal texts and 0 for texts with nothing in common. Comparing each row with each other row is fine for a few thousand rows. For millions, people use hashing methods that find near copies without comparing all pairs.

A program finds what has a pattern. It does not find a wrong fact. "We open at 9" may be a year out of date.

::: idea Read a hundred rows yourself
Pick 100 rows by chance and read each one slowly. Ask: would I be happy if the model answered exactly like this? If more than a few make you say no, go back to the source. Nothing else in this part gives so much for one hour.
:::

::: trap Splitting after copying
You make five wordings of each question, shuffle all rows, and then take 10% away as a test. Now nearly every test question has a sister in the training set. Split **first**, by the thing that must be new, such as the customer, the product or the person. Then make the wordings inside each side.
:::

::: exercise Split by person
You have three wordings for each question about each person. Take 20% away so that no person is in both parts. Then check it.
---
```python run
import random
from corpus import PEOPLE
from make_chat import pairs

people = sorted(PEOPLE)
random.Random(0).shuffle(people)
cut = len(people) // 5
test, training = pairs(people[:cut]), pairs(people[cut:])

print(len(training), "rows to train,", len(test), "rows to test")
print("people in both:", len(set(people[:cut]) & set(people[cut:])))
print("same question in both:",
      len({q for q, _ in training} & {q for q, _ in test}))
```
The whole person moves to one side, with all twelve rows. Shuffling single rows would have put most people on both sides.
:::

::: quiz Your tuned model scores 97% on your test, and users say it is bad. What do you check first?
- [ ] Whether the GPU was fast enough
- [ ] Whether the model has enough weights
- [x] Whether test questions, or near copies of them, are in the training data
---
A very high score together with unhappy users is the typical sign of a leak. The second suspect is a test that does not look like the questions of real users.
:::

::: recap
- Remove copies, near copies, contradictions, private data, empty, over-long and leaked rows.
- Split by person or product before you make variations.
- Read 100 rows with your own eyes. No program does that for you.
:::
