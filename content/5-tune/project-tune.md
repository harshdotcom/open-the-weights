---
title: Project: a model that fills in a form
lead: "One whole job from start to finish: read a story, answer with two facts in a fixed form. You make the data, measure, tune, judge, merge and write the card. Then you do the same with a real small model."
docs: Hugging Face, model cards | https://huggingface.co/docs/hub/model-cards; TRL, SFT trainer | https://raw.githubusercontent.com/huggingface/trl/v1.21.0/docs/source/sft_trainer.md
---
::: strip
```fig h=270 alt="A story goes in, a short line with the person and the place comes out."
box(20, 20, 320, 92, 'One morning, Bela went to the well.\nOmar was there too. Bela and Omar\ntalked for a long time.', {fill:'sand', size:15});
arrow([180, 118], [180, 168], {c:'hot', sw:3}); minnow(248, 142, 1);
box(90, 176, 180, 46, 'Bela, the well.', {fill:'hot', size:18, b:true}); t(180, 252, 'always: person, place, full stop', {size:14, c:'soft'});
```
The job: free text in, fixed form out. Companies need this every day, for mails, bills and reports.

```fig h=270 alt="Before tuning 0 of 100 answers are right, after tuning 96 of 100."
t(180, 24, '100 stories it never saw', {b:true});
bars(8, 56, [['before', 0, 'neg'], ['after', 96, 'hot']], {w:200, lw:74, rh:66, size:16, fmt:v => v + '%', max:100});
t(180, 220, 'about 200 steps with a LoRA', {size:14, c:'soft'}); t(180, 242, 'a few seconds on a processor', {size:14, c:'soft'});
```
What you will have at the end: a measured gain, on questions that were kept apart.
:::

## 1. The job on one page

Write this down before any code. If you cannot fill it in, you are not ready to train.

| | For Minnow | For a real job |
|---|---|---|
| In | A short story | A customer mail |
| Out | `Person, place.` | Order number, topic, urgency, as JSON |
| Right means | Exactly equal | Each field equal |
| Good enough | 90% | You decide, with the people who use it |
| Simplest rival | A few lines of code | Code, or a large model with a prompt |

## 2. Data and split

The stories come from `corpus.py`, and a small rule finds the right answer. The rule works only because we know how these stories are built. For real mails, people write the answers.

```python run file=task.py
import random, re
from corpus import PLACES, story
from finetune import chat
from minnow import tokenizer

tok = tokenizer()

def make(n, seed):
    """n pairs: a story, and 'Person, place.'"""
    r, out = random.Random(seed), []
    while len(out) < n:
        text = " ".join(re.findall(r'[^.!]*[.!]"?', story(r))[:3])
        text = re.sub(" +", " ", text).strip()
        who = re.match(r"(?:[^,]*, )?([A-Z][a-z]+)", text).group(1)
        where = [p for p in PLACES if p in text]
        if len(where) == 1:                  # skip stories that are unclear
            out.append((text, f"{who}, {where[0]}."))
    return out

train_rows = make(600, 1)
seen = {text for text, _ in train_rows}
test_rows = [p for p in make(150, 2) if p[0] not in seen][:100]

if __name__ == "__main__":
    print(train_rows[0])
    print("training", len(train_rows), " different", len(seen),
          " test", len(test_rows))
    print("longest row:", max(len(chat(tok, *p)[0]) for p in train_rows),
          "tokens, Minnow can read 128")
```

600 rows, but only 597 different ones: three came twice by chance. Three small decisions are in this file. Unclear stories are thrown out, because a row with a doubtful answer teaches doubt. Test stories that also stand in the training rows are removed. And the longest row is checked against the length the model can read.

## 3. Baseline, tune, judge

Everything in one file, so that one command repeats the whole experiment. It measures the old skill too, to see what is [forgotten](@forgetting).

```python run file=project.py with=task.py hl=21-28
import torch
import torch.nn.functional as F
from corpus import stories
from finetune import add_lora, ask, chat, merge_lora, pad, score, train
from minnow import load, save
from task import test_rows, tok, train_rows

LAYERS = ("q_proj", "k_proj", "v_proj", "o_proj",
          "gate_proj", "up_proj", "down_proj")
as_row = lambda s: ([0] + tok.encode(s).ids + [0],) * 2
fresh = pad([as_row(s) for s in stories(200, 999)])

@torch.no_grad()
def report(name, m):
    x, y = fresh
    old = F.cross_entropy(m(x).flatten(0, 1), y.flatten()).item()
    right = score(m, tok, test_rows)
    print(f"{name:14} right {right:4.0%}   story loss {old:.2f}")
    return right, old

before = report("base", load())
torch.manual_seed(0)
m = add_lora(load(), LAYERS, r=8, alpha=16)
rows = [chat(tok, *p) for p in train_rows]
rows += [as_row(s) for s in stories(60, 5)]          # one in eleven is old
train(m, rows, steps=200, lr=2e-3, size=8)
after = report("tuned", m)
save(merge_lora(m), "minnow-form")
again = report("saved, opened", load("minnow-form"))

mine = load("minnow-form")
wrong = [(q, a, ask(mine, tok, q)) for q, a in test_rows
         if ask(mine, tok, q) != a]
for q, a, got in wrong[:3]:
    print("-", q, "\n    right:", a, "  model:", got)
```

From nothing to 96%, and the story loss rose only a little, thanks to the sixty old stories. The saved folder gives the same result as the model in memory, so the export is right.

Now read the wrong ones. The place is right in all three, only the name is wrong: Raju becomes Ravi, Pooja becomes Prem. The model copies the beginning of a name and then finishes it as another name it knows well. That tells you what to add next: more stories with the names it confuses. A number alone would not have told you.

::: hand Is it good enough?
The goal was 90%. The test had 100 stories. Use the [interval](@judge-tuning) rule: with this result, what is the range in which the true value lies?
---
96 of 100 gives a 95% interval from **90% to 98%**. So the goal of 90% is just inside the bottom edge: probably reached, but not with much to spare. With 400 questions you would know better.
:::

## 4. The card

A model without a card is a riddle after three months, also for you. The part between the lines is read by programs. `base_model` and `base_model_relation` tell the world where it comes from.

```python run with=task.py,project.py
import contextlib, io
with contextlib.redirect_stdout(io.StringIO()):
    from project import after, before
from task import test_rows, train_rows

card = f"""---
base_model: minnow-base
base_model_relation: finetune
language: en
---
# minnow-form
Reads a Neelpur story, answers "Person, place."

**Data**: {len(train_rows)} pairs and 60 plain stories, made by corpus.py
**Method**: LoRA r=8, alpha=16, all layers, 200 steps, rate 0.002, merged
**Test**: {len(test_rows)} new stories, exact match
**Result**: {after[0]:.0%} right (base {before[0]:.0%})
**Side effect**: story loss {before[1]:.2f} -> {after[1]:.2f}
**Not for**: other villages, stories with two places, real decisions
"""
open("minnow-form/README.md", "w").write(card)
print(card)
```

The line "Not for" is the most honest one, and the one that most cards lack.

## 5. Now with a real model

The same five steps, with [the script for a small model](@tune-small). Only three things change.

1. **The rows** are your own, in `train.jsonl` and `validation.jsonl`. Make 300 to 500 of them, written or checked by a person, plus a hundred for the test that nobody touches.

```json
{"prompt": [{"role": "user", "content": "Hello, parcel 4471 is late again, I need it on Friday!"}], "completion": [{"role": "assistant", "content": "{\"order\": 4471, \"topic\": \"delivery\", \"urgent\": true}"}]}
```

2. **The model** is `HuggingFaceTB/SmolLM3-3B` in `tune.py`. With LoRA it needs about 7 GB plus room, so it fits on a free notebook GPU of 16 GB.
3. **The test** reads JSON and compares field by field, because "topic" may be right while "urgent" is wrong.

```python plain gpu
import json

def fields_right(answer, right):
    try:
        got = json.loads(answer)
    except json.JSONDecodeError:
        got = None
    if not isinstance(got, dict):              # broken: nothing counts
        return {k: False for k in right}
    return {k: got.get(k) == v for k, v in right.items()}
```

Before you train, test two rivals on the same hundred rows: the untuned model with three examples in its prompt, and a rule in plain code. If one of them reaches your goal, you are done, and that is a good result too. If only the *form* is wrong but the content is right, you may not need tuning at all: a server can [force valid JSON](@force-format).

::: trap The test you look at every day
After the fifth round of "train, look at the wrong test rows, add similar training rows", your test pile has become training data in disguise. Look at wrong rows from the **validation** pile. Keep the test closed until you believe that you are finished.
:::

::: exercise How few rows would have been enough?
Train on 40, 150 and 600 pairs, with the same number of steps, and compare.
---
```python run with=task.py
import torch
from finetune import add_lora, chat, score, train
from minnow import load
from task import test_rows, tok, train_rows

for n in (40, 150, 600):
    torch.manual_seed(0)
    m = add_lora(load(), ("q_proj", "k_proj", "v_proj", "o_proj",
                          "gate_proj", "up_proj", "down_proj"), r=8, alpha=16)
    train(m, [chat(tok, *p) for p in train_rows[:n]], 200, 2e-3, 8)
    print(f"{n:3} pairs: {score(m, tok, test_rows):.0%} right")
```
The first 150 bring almost all of the gain, and the next 450 add two points, which is less than the margin of this test. That is the usual shape, so do not collect thousands of rows before you have tried a hundred. Find out **which** rows are still wrong and write more of those.
:::

::: quiz A rule in plain code gets 97% on your test, your tuned model 95%. What do you use?
- [x] The rule, it is cheaper, faster and you can read it
- [ ] The model, because it is modern
- [ ] Both together, and take the average
---
A tuned model earns its place where rules fail: free wording, spelling mistakes, new cases. Keep testing the rule on fresh mails, and come back to the model if it falls behind.
:::

::: recap
- One page first: in, out, what "right" means, what is good enough, the simplest rival.
- Split before you train. Baseline before you train.
- One command repeats everything: data, training, judging, merging.
- Write the card on the same day, with the result, the side effect and "not for".
:::
