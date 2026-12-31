---
title: Twenty questions of your own
lead: "In one afternoon you can build a test that no model has seen and that measures your job. You write it, score two models with it, and learn how much 20 questions can prove."
docs: Holistic Evaluation of Language Models | https://crfm.stanford.edu/helm/; The Leaderboard Illusion | https://arxiv.org/abs/2504.20879
---
::: strip
```fig h=260 alt="A sheet of twenty squares. Minnow-chat has 12 right, minnow-base none."
[['minnow-chat', 90, i => i < 12], ['minnow-base', 270, () => false]].forEach(([n, x, ok]) => { t(x, 30, n, {mono:true, b:true, size:14}); range(20, i => { const u = x - 62 + (i % 4) * 32, v = 48 + Math.floor(i / 4) * 32; box(u, v, 28, 28, '', {}); ok(i) ? tick(u + 14, v + 14, 6) : cross(u + 14, v + 14, 5); }); });
t(90, 236, '12 of 20', {b:true, size:18, c:'neg'}); t(270, 236, '0 of 20', {b:true, size:18, c:'pos'});
```
The same 20 questions for both. One row of the sheet is one person of the village.

```fig h=260 alt="With 20 questions a score of 60 percent can mean anything from 39 to 78. With 200 questions, 53 to 67."
t(180, 28, 'you measured 60%. The truth lies in', {b:true, size:14});
const X = v => 80 + (v - 30) * 4.9; [40, 60, 80].forEach(v => { line(X(v), 50, X(v), 206, {op:.5}); t(X(v), 226, v + '%', {size:13, c:'soft'}); });
[['20\nquestions', 38.7, 78.1], ['100\nquestions', 50.2, 69.1], ['200\nquestions', 53.1, 66.5]].forEach(([n, a, b], i) => { const y = 72 + i * 50; t(72, y - 2, n, {a:'end', size:13}); path(`M${X(a)} ${y}H${X(b)}`, {c:'pos', sw:9}); dot(X(60), y, 6, 'hot'); });
t(180, 250, '95% intervals', {size:13, c:'soft'});
```
Twenty questions find a bad model quickly. They cannot separate two good ones.
:::

## Write the questions

A good test looks like Tuesday at work, not like a school exam.

- **10 normal cases.** Take them from real mails, chats or tickets. Remove names and numbers of real people.
- **6 difficult ones.** Long input, spelling mistakes, two languages in one sentence, a missing detail.
- **4 where the right answer is "no" or "I don't know".** A model that always answers is dangerous, and only such questions show it.

Write the right answer down **before** you see any model answer. Keep the file on your own computer, and never paste it into a public page. Otherwise it can end up in training data.

## Score it

Each line has a question and a right answer. The score is the share that is right. Here is the test for our village: four questions about each of five people.

```python run
from corpus import questions
from finetune import ask
from minnow import load, tokenizer

tok = tokenizer()
test = questions(["Asha", "Ravi", "Meera", "Dev", "Tara"])

for name in ("minnow-base", "minnow-chat"):
    model = load(name)
    answers = [ask(model, tok, q) for q, _ in test]
    right = [got == want for got, (_, want) in zip(answers, test)]
    print(f"{name}: {sum(right)} of {len(test)}")
    for i in (0, 12, 18):
        print("   ", test[i][0], "->", answers[i][:42])
```

The number is only half of the result. **Read the wrong answers.** `minnow-base` does not answer at all: it goes on with the text, because nobody taught it to answer. `minnow-chat` answers in perfect form, about the wrong person. These are two different illnesses, and they need two different cures.

There is also a lesson about the test. `minnow-chat` was trained on questions about Asha, Ravi and Meera, and never on questions about Dev and Tara. So the 12 right answers are the ones it had practised, and only the last eight questions tested something new. That is why your own questions must be new to the model.

Exact comparison works here because each answer has one form. For free text, choose the simplest check that works:

| Answer | Check |
|---|---|
| One word, number, label | equal, after removing spaces and capitals |
| A fact inside a sentence | the right word is in it, and no wrong one |
| Code | run it with a test |
| JSON | parse it, compare the fields |
| Summary, polite reply | a person looks at two answers without names |

::: trap A test that is unfair to one model
`minnow-base` got 0 of 20. Does it know nothing about Dev and Tara?

```python run
from minnow import load, tokenizer, say

for start in ("Dev is a", "Tara likes", "Tara is a"):
    print(say(load("minnow-base"), tokenizer(), start, 6))
```

It knows them. The test asked in a form that it had never learned. Before you call a model bad, check that you used its own chat format and the settings from its page.
:::

## Compare two models blind

If a person judges, hide the names. We like the answer of a famous model more when we know that it is famous.

```python run
import random

pairs = [("Reply A1 ...", "Reply B1 ..."), ("Reply A2 ...", "Reply B2 ..."),
         ("Reply A3 ...", "Reply B3 ...")]          # (model A, model B)
r, key = random.Random(3), []
for number, pair in enumerate(pairs, 1):
    order = [0, 1]
    r.shuffle(order)
    key.append("AB"[order[0]])
    print(f"{number}. left: {pair[order[0]]}   right: {pair[order[1]]}")
print("open this only at the end, left was:", key)
```

Mark left, right or equal for each number. Then open the key and count.

## What twenty questions can prove

Two models answer the same 20 questions. They agree on 10. On the other 10, A wins 8 and B wins 2. Is A better, or was it luck? Compare with a fair coin: how often would 10 throws be at least this uneven?

```python run
from math import comb

def luck(a, b):
    n = a + b
    return min(1, 2 * sum(comb(n, i) for i in range(max(a, b), n + 1)) / 2 ** n)

for a, b in [(4, 2), (8, 2), (9, 1), (12, 0)]:
    print(f"A wins {a:2}, B wins {b}: luck does this in {luck(a, b):.2%} of cases")
```

::: idea Look only where they differ
Questions that both models get right, or both get wrong, tell you nothing about which one is better. Count the wins where they differ. Below about 5% luck is a poor explanation.
:::

So 8 to 2 looks clear and is not yet proof. Add 20 more questions of the kind where they differed. When two models stay equal, take the smaller or the cheaper one.

::: exercise Judge a result
Model A: 15 of 20. Model B: 13 of 20. They differed on 6 questions, A won 4 and B won 2. Your friend wants to pay three times more for A. What do you say?
---
4 to 2 happens by luck in about 69% of cases, so the test shows no difference between them. Take B, or write 30 more questions before you spend the money.
:::

::: quiz Which question belongs in your own test for a shop's help bot?
- [ ] "What is the capital of Mongolia?"
- [x] "hi my order not come its 9 days, what now??"
- [ ] A question from a well-known public benchmark
---
It looks like a real message. The first tests facts that the bot does not need. The last may have been in the training data.
:::

::: recap
- 20 questions from real work, with the answers written first, some of them with "no" as the answer.
- Score, and then read every wrong answer.
- Use each model in its own format, and hide the names when a person judges.
- Count only the questions where two models differ. Equal models: take the smaller.
- Keep this file. It is also the gate for every later [update](@update-safely).
:::
