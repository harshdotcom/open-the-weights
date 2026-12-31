---
title: Where good examples come from
lead: "Write them, collect them, or let a stronger model draft them. Whichever you choose, a check stands between the source and the training file."
docs: The Curse of Recursion (model collapse) | https://arxiv.org/abs/2305.17493; Is Model Collapse Inevitable? | https://arxiv.org/abs/2404.01413; Tulu 3 | https://arxiv.org/abs/2411.15124
---
::: strip
```fig h=260 alt="Three sources, people, old records and a stronger model, all pass through one check before they become training rows."
const s = [box(8, 16, 136, 44, 'you write', {fill:'sand'}), box(8, 80, 136, 44, 'old records', {fill:'sand'}), box(8, 144, 136, 44, 'a stronger model', {fill:'sand', size:14})];
const c = box(196, 70, 60, 64, 'check', {fill:'hot', b:true, size:14.5}), r = box(294, 70, 58, 64, 'rows', {fill:'pos', b:true});
s.forEach((b, i) => arrow([148, b.r[1]], [192, 88 + i * 14])); arrow([258, 102], [290, 102]); arrow([226, 138], [226, 196], {c:'soft'}); t(226, 216, 'thrown away', {size:14, c:'soft'}); t(180, 248, 'no source skips the check', {size:14});
```
Three springs, one gate. The gate is the part most people leave out.

```fig h=260 alt="Bars of how many of twelve kinds are left. When a model learns only from its own texts it falls from 12 to 5 to 2. When real data stays, all 12 remain."
const X = [0, 10, 20, 30, 40], g = plot(50, 34, 290, 160, [{p:X.map(x => [x, 12]), c:'neg', dots:true}, {p:X.map((x, i) => [x, [12, 5, 4, 4, 2][i]]), c:'pos', dots:true}], {y0:0, y1:12, yt:[[0,'0'],[6,'6'],[12,'12']], xt:X.map(x => [x, x + '']), xl:'generations', yl:'kinds of sentence left'});
t(230, 58, 'real data stays in', {c:'neg', size:14}); t(232, 105, 'only its own words', {c:'pos', size:14});
```
A small experiment from this page: what is left when each generation learns only from the texts of the one before.
:::

## Three sources

**Write them yourself.** Fifty rows by someone who really knows the job are the best start there is. Give the writers one page of rules first (how long, which tone, what to do when the answer is unknown), or you will get three styles in one file. Include the hard cases, and some rows where the right answer is "I don't know" or "please ask a person".

**Use old records.** Support letters, corrected reports, filled forms. They show what people really ask. Check that you are allowed to use them, take [private data](@data-clean) out, and keep only answers you would give again.

**Let a stronger model write drafts.** This is called synthetic data. Give the model a few of your best rows, and ask for new ones on named topics. It is fast and cheap, and it copies its own errors and habits into your file. So check each row, by program where you can and by eye where you can't.

::: note May I train on what another model wrote?
Look it up **before** you make 10,000 rows. The terms of the stronger model decide, and they differ. Read on 31 December 2026: MIT and Apache 2.0 models set no limit on this. The older Gemma terms treat a model trained on Gemma's output to perform like it as a Gemma model, with the same conditions. The Llama 4 licence allows it, and asks that a model you distribute has a name beginning with "Llama". Services with closed models have terms of their own. This is not legal advice: [What each licence allows](@licences) shows where to look.
:::

## Turn facts into rows

If you have a table of facts, a template can write the rows, and the same table can check them. Here the last two "drafts" come from an imaginary careless writer.

```python run
import random
from corpus import PEOPLE

ASK = {"What does {n} like to eat?": 2, "Which animal does {n} have?": 3,
       "Tell me the job of {n}.": 4, "Is {n} a {x}?": 4}
r, rows = random.Random(0), []
for name in list(PEOPLE)[:7]:
    fact = PEOPLE[name]
    for q, field in ASK.items():
        true = fact[field]
        shown = r.choice([true, "sailor"])       # some questions need a "no"
        a = (("Yes" if shown == true else "No") + f", {name} is a {true}."
             if "{x}" in q else
             f"{name} is a {true}." if field == 4 else
             f"{name} {'has' if field == 3 else 'likes'} {true}.")
        rows.append((q.format(n=name, x=shown), a, name, true))
rows += [("What does Dev like to eat?", "Dev likes mangoes.", "Dev", "bread"),
         ("Tell me the job of Tara.", "She works hard.", "Tara", "singer")]

ok = [row for row in rows if row[2] in row[1] and row[3] in row[1]]
for q, a, *_ in rows[:4] + rows[-2:]:
    print("keep " if (q, a) in [(x[0], x[1]) for x in ok] else "throw", q, "->", a)
print(len(rows), "drafts,", len(ok), "kept")
```

Two things to copy from this. Some questions need the answer **no**, or the model learns that every question means yes. And the check does not ask "is it nice", it asks "does the true fact stand in the answer". A check that a program can do is worth a lot of careful design.

## Don't let models eat only their own words

What if a model learns from texts that a model wrote, and the next one learns from those, and so on? You can play it with a bag of 100 cards. Twelve kinds of sentence are in the bag, some common, some rare. Each new generation is made by drawing 100 times from the bag before it. Each drawn card is copied and put back.

::: predict How many of the 12 kinds are left after 40 generations?
```python run
import random

counts = [40, 20, 12, 8, 6, 4, 3, 2, 2, 1, 1, 1]
real = [kind for kind, n in enumerate(counts) for _ in range(n)]

for keep_real in (False, True):
    r, bag, left = random.Random(0), list(real), []
    for generation in range(41):
        if generation % 10 == 0:
            left.append(len(set(bag)))
        written = r.choices(bag, k=100)
        bag = real + written if keep_real else written
    print("real texts kept:  " if keep_real else "only model texts: ", left)
```
---
With only its own words, the bag falls from 12 kinds to 5 after ten rounds, and to 2 after forty. Nobody took the rare ones out. A kind that by chance is not drawn once can never come back.

With the real texts kept in the bag, all twelve kinds stay for ever.
:::

A paper of 2023 found the same loss of the rare in real language models and called it **model collapse**. A paper of 2024 looked closer: it happens when made-up data **replaces** the real data in each round. When it is **added** to the real data, the collapse stays away. So synthetic rows are a good addition, and your real rows stay in the file.

::: trap All rows in one voice
Ask a model for 1,000 questions, and hundreds of them begin the same way. Real users write "price??" and half sentences. Ask for named situations (angry, in a hurry, writes in Hindi, wrong product name), mix in real questions, and look at the first three words of all rows: if a few openings cover most of the file, the data is thin.
:::

::: exercise Find the thin places
Count how often each opening of two words appears in Minnow's own question set. Is it varied?
---
```python run
from collections import Counter
from make_chat import SEEN, pairs

rows = pairs(SEEN)
first = Counter(" ".join(q.split()[:2]) for q, _ in rows)
for words, n in first.most_common(6):
    print(f"{words:14} {n / len(rows):4.0%}")
print(len(first), "different openings in", len(rows), "rows")
```
It looks like 39 openings, but thirty of them are "Does" plus a name, as in "Does Asha have an animal?". Behind the 360 rows stand only twelve sentence patterns. A person who types "Zoya job?" meets a model that has never seen such a question. For real use this set would be too thin.
:::

::: quiz You need 2,000 rows and have 80 excellent ones. What is a sound plan?
- [ ] Copy the 80 rows 25 times
- [x] Let a stronger model write variations, check each one, and keep the 80 in the file
- [ ] Let a model write 2,000 rows and drop the 80, so that the style is even
---
Copies add no variety. Dropping the real rows takes away the only part you know is right. Drafts plus a check plus the originals gives variety and keeps the ground under it.
:::

::: recap
- Fifty rows by an expert are the best beginning.
- Old records show real questions; a stronger model gives quantity. Both need a check.
- Read the terms of the model that writes your data.
- Add synthetic rows to real ones. Never replace the real ones.
:::
