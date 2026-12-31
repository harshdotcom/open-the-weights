---
title: New skill, lost skill
lead: "Teach a model one thing, and it can lose another without a warning. You measure what Minnow forgets, then bring most of it back with forty old texts."
docs: TRL, LoRA Without Regret | https://raw.githubusercontent.com/huggingface/trl/v1.21.0/docs/source/lora_without_regret.md; Editing Models with Task Arithmetic | https://arxiv.org/abs/2212.04089
---
::: strip
```fig h=260 alt="Two things measured for three models: the base tells stories well and answers nothing; the model tuned on questions only answers but tells stories badly; the model with some old stories mixed in does both."
t(180, 22, 'both skills at once', {b:true});
const q = plot(56, 48, 270, 150, [{p:[[0, .32]], c:'n'}], {x0:0, x1:60, y0:0, y1:1.2, xt:[[0,'0%'],[20,'20%'],[40,'40%'],[60,'60%']], yt:[[0,'0'],[.5,'0.5'],[1,'1.0']], xl:'new questions answered right', yl:'story loss (low is good)'});
const P = [[0, .32, 'neg', 'base', 14, 5, 'start'], [36, .97, 'pos', 'questions only', 13, -9, 'start'], [38, .43, 'hot', '+ 40 old stories', 0, -14, 'm']];
P.forEach(([a, b, c, l, dx, dy, an]) => { const [x, y] = q.at(a, b); dot(x, y, 7, c); t(x + dx, y + dy, l, {a:an, size:14, c}); });
```
The best corner is bottom right: many right answers, low story loss. Tuning on questions alone goes right, but also far up. Each tuned point is the average of four runs.

```fig h=260 alt="A batch of sixteen rows, most of them new questions and a few old stories mixed in."
t(180, 22, 'one batch of 16 rows', {b:true});
[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15].forEach(i => { const old = i === 5 || i === 12; box(40 + (i % 4) * 72, 44 + Math.floor(i / 4) * 40, 64, 32, old ? 'story' : 'Q + A', {fill: old ? 'neg' : 'pos', size:13}); });
t(180, 232, '1 or 2 rows of 16 are old', {c:'soft', size:14});
```
The cure is small. A few rows of the old kind in the mix remind the weights of what they already do.
:::

## Measure the old skill too

A test set for the new task only shows the new task. Minnow learned to tell stories in [its first training](@train-minnow). So keep 200 stories that it has never read, and measure its loss on them before and after.

```python run file=both.py
import torch
import torch.nn.functional as F
from corpus import questions, stories
from finetune import chat, pad, score, train
from make_chat import HELD, SEEN, pairs
from minnow import load, say, tokenizer

tok = tokenizer()
as_row = lambda s: ([0] + tok.encode(s).ids + [0],) * 2
fresh = pad([as_row(s) for s in stories(200, 999)])
rows = [chat(tok, q, a) for q, a in pairs(SEEN)]

@torch.no_grad()
def report(name, m):
    x, y = fresh
    story = F.cross_entropy(m(x).flatten(0, 1), y.flatten()).item()
    print(f"{name:17} story loss {story:.2f}"
          f"   new people right {score(m, tok, questions(HELD)):.0%}")

if __name__ == "__main__":
    report("base", load())
    m = load()
    train(m, rows, 300, 1e-3)
    report("questions only", m)
    print(say(m, tok, "One morning, Asha", 40))
```

Now Minnow answers. But its story loss is about three times as high, and its story is short and thin. Nobody asked it to unlearn anything. The steps that made answers better moved weights that stories also use, and no row in the data complained.

This is called **catastrophic forgetting**. A large model does the same. Tune it only on short support answers, and it may get worse at long texts, at code, or at saying no.

## Let old rows complain

The simplest cure is to put rows of the old kind into the data. Then every step has to keep both.

```python run with=both.py
from both import as_row, report, rows, say, stories, tok, train
from minnow import load

old = [as_row(s) for s in stories(40, 5)]
m = load()
train(m, rows + old, 300, 1e-3)
report("+ 40 old stories", m)
print(say(m, tok, "One morning, Asha", 40))
```

Forty stories among 360 questions, one row in ten, bring back most of the skill. In this run the new skill looks better too, 48% against 28%. But you know that this number [moves a lot by luck](@data-how-much). So train both again, with the rows in three other orders:

```python run with=both.py
from both import as_row, report, rows, stories, train
from minnow import load

old = [as_row(s) for s in stories(40, 5)]
for order in (1, 2, 3):
    for name, data in (("questions only", rows), ("+ 40 old stories", rows + old)):
        m = load()
        train(m, data, 300, 1e-3, seed=order)
        report(name, m)
```

The story loss is nearly the same each time, so that gain is real. The gain in new answers was luck: over all four runs both ways give about the same, 36% and 38%. The old stories protect the old skill, and the new one pays nothing for it.

```fig w=720 h=190 alt="Story loss of three models as bars: base 0.32, questions only, and with forty stories."
t(16, 24, 'loss on 200 stories it never read (lower is better)', {a:'start', c:'soft', size:14});
bars(16, 40, [['base', .32, 'neg'], ['questions only', .97, 'pos'], ['+ 40 old stories', .44, 'hot']], {w:420, lw:150, rh:44, size:15, fmt:v => v.toFixed(2)});
```

::: trap "I do not have the old data"
For an open-weight model you rarely do. You do not need the original. Take a small part of an open general data set, such as `allenai/tulu-3-sft-mixture`, or let the model itself answer a few hundred general questions **before** you tune it, and keep those answers as old rows. Check the [licence](@licences) of any data set you add.
:::

## Four ways to forget less

1. **Mix old rows in.** Start with 10% and measure. It costs a little training time.
2. **Take fewer and smaller steps.** Stop when the new questions stop improving ([curves](@read-curves)).
3. **Use a LoRA.** The change has to go through thin tables, so it is more limited, and you can always take the LoRA off again. You test this below.
4. **Go back part of the way.** Mix the tuned weights with the base, as in [Change weights without training](@edit-by-hand).

For a real model the "old skill" is not one number. Keep a list of 20 to 50 prompts that have nothing to do with your task: a summary, some code, a sum, a polite refusal, your other languages. Run them before and after, and read the answers side by side.

::: exercise Does a LoRA forget less?
Train a LoRA of rank 4 on all layers with the questions only, 300 steps at 0.001. Compare its story loss with "questions only".
---
```python run with=both.py
import torch
from both import report, rows, train
from finetune import add_lora
from minnow import load

torch.manual_seed(0)
m = add_lora(load(), ("q_proj", "k_proj", "v_proj", "o_proj",
                      "gate_proj", "up_proj", "down_proj"), 4, 8)
train(m, rows, 300, 1e-3)
report("LoRA, no stories", m)
```
It forgets less than full training did, but it does forget. A LoRA is not a promise that the old skills are safe. Forty old stories protected the stories better.
:::

::: quiz After tuning, your model scores 92% on your task, up from 60%. What do you check before you use it?
- [ ] Nothing, the task score is what counts
- [x] The prompts that have nothing to do with the task, before and after
- [ ] Only that the training loss is below 0.1
---
The task score cannot see what was lost elsewhere. If people will also ask other things, or if the model must sometimes refuse, those answers belong in your test.
:::

::: recap
- Training on one task quietly weakens others. It is normal, not a bug.
- Measure an old skill before and after, or you will not notice.
- About one old row in ten is a good first try.
- A LoRA forgets less, not nothing.
:::
