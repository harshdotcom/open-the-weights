---
title: How many examples are enough
lead: "Fewer than most people think, if they are good and differ from each other. You measure it yourself: train on half, train on all, compare."
docs: LIMA: Less Is More for Alignment | https://arxiv.org/abs/2305.11206; Fine-tuning best practices (OpenAI) | https://developers.openai.com/api/docs/guides/fine-tuning-best-practices.md; Tuning guide (Google Cloud) | https://docs.cloud.google.com/vertex-ai/generative-ai/docs/models/gemini-supervised-tuning-about
---
::: strip
```fig h=270 alt="Score against the number of people in the training data. On the people it trained on Minnow is always at 100 percent. On ten people never asked about it rises from 0 to 32 percent."
const P = R.chat_log.people;
const g = plot(58, 34, 284, 172, [{p:P.map(q => [q[0], q[1] * 100]), c:'neg', dots:true}, {p:P.map(q => [q[0], q[2] * 100]), c:'pos', dots:true}], {y0:0, y1:100, x0:2, x1:30, yt:[[0,'0%'],[50,'50%'],[100,'100%']], xt:[[2,'2'],[10,'10'],[20,'20'],[30,'30']], xl:'people in the training data', yl:'right answers'});
t(200, 58, 'people it trained on', {c:'neg', size:14}); t(200, 154, 'ten other people', {c:'pos', size:14});
```
Five real training runs of Minnow. The upper line looks perfect from the start, and tells you nothing. Watch the lower one.

```fig h=270 alt="Asked about Dev, the model answers with a true fact about Diya. Asked about Raju, with a true fact about Ravi."
const r = (y, q, a, n) => { t(12, y, q, {a:'start', size:14, c:'sand'}); box(12, y + 12, 236, 34, a, {fill:'card', size:14.5}); t(262, y + 34, n, {a:'start', size:14, c:'pos'}); };
r(26, 'What does Dev like to eat?', 'Diya likes mangoes.', 'true, but\nnot Dev'); r(108, 'Which animal does Raju have?', 'Ravi has a brown dog.', 'true, but\nnot Raju'); 
t(12, 190, 'What is the work of Omar?', {a:'start', size:14, c:'sand'}); box(12, 202, 236, 34, 'Omar is a teacher.', {fill:'card', size:14.5}); tick(276, 219);
```
Three answers of minnow-chat about people it was never asked about. When it is wrong, it often takes a person with a similar name.
:::

## What the curve says

All forty people are in the stories, so the base model has read their facts. Fine-tuning on questions should teach one new thing: **look up the person in the question and answer in this form**. To test that, ten people were kept out of the questions. The test asks only about them.

- **With 2 or 5 people** in the training data, Minnow answers 0% about the ten others. It has learned the few answers by heart.
- **With 10, 20 and 30 people** it reaches 8%, 16% and 32%. The more different people it practises with, the more it looks at the name instead of repeating.
- **The curve is still rising at 30.** So here the next thing to try is more people.

32% is not a good score. `minnow-chat`, which trained longer and with stories mixed in, reaches 46% on the same ten people. Nearly all of its wrong answers have the right form, and most of them are true sentences about somebody else. Minnow is tiny, and it mixes up names that are written alike. A large model has met millions of questions before you begin, so it needs far fewer examples. Take the **method** from this picture, not the numbers.

## Different beats many

You have time to write 120 rows. Should you ask about 10 people in three ways each, or about 30 people in one way?

::: predict Same number of rows, same training time. Which set wins on the ten people it never saw?
```python run
from corpus import questions
from finetune import chat, score, train
from make_chat import HELD, SEEN, pairs
from minnow import load, tokenizer

tok = tokenizer()
sets = {"10 people, 1 wording, 3 copies": questions(SEEN[:10]) * 3,
        "10 people, 3 wordings": pairs(SEEN[:10]),
        "30 people, 1 wording": questions(SEEN)}
for name, qa in sets.items():
    m = load()
    train(m, [chat(tok, q, a) for q, a in qa], steps=200)
    print(f"{name:32} {len(qa)} rows, new people:"
          f" {score(m, tok, questions(HELD)):4.0%}")
```
---
Thirty different people win, with the same 120 rows and the same time. Copies of a row add nothing to learn from.

Is 10% really better than 5%? On 40 questions that is a difference of two answers, so no: it can be luck, as the box about luck below shows. The lead of the third set is safer. We repeated this run with three other orders of the rows, and thirty people won each time. They also won when the test asked in all three wordings.
:::

The general rule: put variety where the real questions will vary. If your users ask about a thousand products, a hundred rows about one product teach the model that product.

## Where to start with a real model

| Source | Advice |
|---|---|
| OpenAI's guide | at least 10, start with 50 good ones; improvement usually shows at 50 to 100 |
| Google's guide for Gemini | start with 100, up to thousands if needed |
| LIMA (2023), 65B model | 1,000 chosen examples gave a strong assistant |

These pages were read on 31 December 2026. OpenAI's tuning service is closed to new users, but the advice about data still holds. The same guide has the best idea of all: expect about the same gain each time you **double** the data. So you can see the future of your curve before you pay for it.

::: steps The doubling test
```fig h=150 alt="Hold back a test set first."
stack(20, 40, 320, 40, [['training rows', 80, 'sand'], ['test', 20, 'hot']]); t(180, 116, 'never train on the yellow part', {c:'soft', size:14});
```
Take 50 to 100 rows away first. This is the test, and it never moves.

```fig h=150 alt="Train on half of the rows."
stack(20, 40, 320, 40, [['half', 40, 'pos'], ['', 40, 'card'], ['test', 20, 'hot']]); t(180, 116, 'score A', {b:true});
```
Train on half of the rows and score.

```fig h=150 alt="Train on all rows."
stack(20, 40, 320, 40, [['all of them', 80, 'pos'], ['test', 20, 'hot']]); t(180, 116, 'score B', {b:true});
```
Start again from the base model, train on all rows and score.

```fig h=150 alt="The difference tells what the next doubling may bring."
t(180, 44, 'B is clearly better than A', {size:15}); t(180, 70, 'write more rows', {b:true, c:'pos'}); t(180, 108, 'B is about the same as A', {size:15}); t(180, 134, 'more rows like these hardly help', {b:true, c:'neg'});
```
The gain from A to B is a fair guess of what the next doubling will bring.
:::

::: trap Scores move by luck too
Train Minnow three times on the same 360 rows and only shuffle them differently. The score on new people changes by a lot:

```python run
from finetune import chat, score, train
from make_chat import HELD, SEEN, pairs
from minnow import load, tokenizer

tok = tokenizer()
rows = [chat(tok, q, a) for q, a in pairs(SEEN)]
for shuffle in range(3):
    m = load()
    train(m, rows, steps=200, seed=shuffle)
    print(f"order {shuffle}: {score(m, tok, pairs(HELD)):.0%}")
```

So a small step between two runs proves nothing. Every point of the curve above is one single run. Its direction can be trusted, its exact height can't.
:::

::: quiz With 200 rows your test score is 61%, with 400 rows it is 74%. What do you do?
- [ ] Stop, 400 is more than the guides ask for
- [x] Write more rows, because the last doubling still helped
- [ ] Train longer on the same rows until it shows 100%
---
The curve is rising, so data is what limits you. Repeating the same rows pushes the score on **those rows** to 100% and may do nothing for new questions, as the upper line of the first picture shows.
:::

::: recap
- Begin with 50 to 100 excellent rows and a test set that never moves.
- Judge only by questions the model did not train on.
- Variety where users vary beats more rows of the same.
- Compare half with all: that tells you whether to write more.
:::
