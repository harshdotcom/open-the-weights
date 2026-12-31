---
title: Train a whole model in four minutes
lead: "Here is everything between random numbers and a model that writes stories: one script of 40 lines, its real log, and what the model wrote on the way."
docs: SmolLM3, how a real 3-billion model was trained | https://huggingface.co/blog/smollm3
---
::: strip
```fig h=270 alt="The loss of the real Minnow run falls from 6.25 to 0.38 in 5,000 steps, most of it in the first 300."
const L = R.log, q = plot(46, 40, 278, 172, [{p: L.map(r => [Math.max(r[0], 30), r[2]]), c:'pos', sw:3}], {xlog:true, x0:30, x1:5000, y0:0, y1:6.6, xt:[[30, '0'], [100, '100'], [1000, '1,000'], [5000, '5,000']], yt:[[0, '0'], [2, '2'], [4, '4'], [6, '6']], xl:'step (the axis is squeezed: 100, 1,000 ...)', yl:'loss on stories it never saw'});
t(118, 72, '6.25, random', {a:'start', size:14}); t(322, 188, '0.38', {a:'end', b:true, c:'pos', size:15});
```
The real run. The first 300 steps bring almost everything, the other 4,700 polish it.

```fig h=270 alt="Four steps repeat: take text, guess, measure, nudge."
const s = [['take 32 pieces of text', 'sand'], ['guess every next token', 'card'], ['measure the loss', 'hot'], ['find all slopes', 'pos'], ['move every weight a little', 'neg']];
s.forEach(([a, c], i) => { box(30, 14 + i * 44, 224, 34, a, {fill:c, size:14.5}); }); arrow([258, 207], [258, 31], {bend:.28, c:'soft'}); t(326, 116, '5,000', {b:true}); t(326, 136, 'times', {size:14, c:'soft'}); t(142, 256, 'that is the whole of training', {c:'soft', size:14});
```
The same five lines run for a model of any size. Large runs only add machines.
:::

## The script

Nothing here is new. The data is text cut into tokens. The model is the one from [part 2](@whole-model). The loss, the slopes, the optimiser and the schedule come from the last five lessons.

```python run file=train.py hl=37-41
import sys, time, math, torch
import torch.nn.functional as F
from corpus import stories
from minnow import Minnow, tokenizer, say

steps = int(sys.argv[1]) if len(sys.argv) > 1 else 60
top_rate, size, length = 3e-3, 32, 96
torch.manual_seed(0)
tok = tokenizer()

def as_tokens(texts):                          # 0 marks the end of a story
    return torch.tensor([t for e in tok.encode_batch(texts) for t in e.ids + [0]])

data = as_tokens(stories(40_000))              # to learn from
held = as_tokens(stories(500, seed=99))        # only to measure

def batch(source, n, seed=None):
    g = torch.Generator().manual_seed(seed) if seed is not None else None
    at = torch.randint(len(source) - length, (n,), generator=g)
    rows = torch.stack([source[i:i + length + 1] for i in at])
    return rows[:, :-1], rows[:, 1:]           # the text, and the text one later

def loss_of(x, y):
    return F.cross_entropy(model(x).flatten(0, 1), y.flatten())

def rate(step):                                # warm-up, then a slow fall
    down = 0.5 * (1 + math.cos(math.pi * step / steps))
    return top_rate * min(1, (step + 1) / 100) * (0.05 + 0.95 * down)

model = Minnow()
opt = torch.optim.AdamW(model.parameters(), lr=top_rate, betas=(0.9, 0.95))
print(f"{len(data):,} tokens, "
      f"{sum(p.numel() for p in model.parameters()):,} weights")
for step in range(steps):
    for group in opt.param_groups:
        group["lr"] = rate(step)
    loss = loss_of(*batch(data, size))
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    if step % max(1, steps // 5) == 0 or step == steps - 1:
        with torch.no_grad():
            print(f"step {step:4}  loss {loss.item():.2f}  "
                  f"held-out {loss_of(*batch(held, 32, seed=7)).item():.2f}")
print(say(model, tok, "One morning, Asha", 20))
```

You see 60 steps, so that the page can run it in seconds. `python train.py 5000` is the full run. On four processor cores it takes about 4 minutes. The Minnow of this course was made with the same settings. Yours will reach nearly the same loss, but its batches are drawn differently, so its stories will differ a little.

One line is new: `clip_grad_norm_`. If one batch gives a very large gradient, it is shortened to length 1. This keeps a single strange text from throwing the model far off.

## What it wrote on the way

The full run saved the model at a few points. Give each of them the same three words.

```python run
from minnow import load, tokenizer, say

tok = tokenizer()
for name in ["checkpoints/step-0", "checkpoints/step-50",
             "checkpoints/step-200", "checkpoints/step-1000", "minnow-base"]:
    print(name.split("/")[-1])
    print("   ", say(load(name), tok, "One morning, Asha", 30))
```

Read them from top to bottom:

- **Step 0**: noise. It repeats one token.
- **Step 50**: it knows common words, and forgets who the story is about.
- **Step 200**: whole sentences. "He" for Asha is wrong, and the old key is about to turn into something red.
- **Step 1000**: the right pronoun, one plot, two people.
- **The end**: a story that you could not tell from the real ones.

Nobody programmed this order: first which tokens are common, then which follow each other, then grammar, then facts that depend on a name far back. Each needs a longer look into the text than the last.

::: predict The full run read 5,000 batches of 32 pieces with 96 tokens. Did Minnow see its training text once, or many times?
```python run
from corpus import stories
from minnow import tokenizer

tok = tokenizer()
text = sum(len(e.ids) + 1 for e in tok.encode_batch(stories(40_000)))
read = 5000 * 32 * 96
print(f"training text: {text:,} tokens")
print(f"read:          {read:,} tokens, {read / text:.1f} times the text")
print(f"tokens for each weight: {read / 217_664:.0f}")
```
---
About seven and a half times. One full pass is called an **epoch**. Large models read most of their text only once, because there is so much of it.
:::

## How good could it get?

The loss stops near 0.38 on these cut pieces. Is that bad? Think of what no model can know: which person a story is about, which place, which plot. We wrote the program that makes the stories, so we can count these choices exactly.

```python run
from math import log
from corpus import stories
from minnow import load, tokenizer
import torch, torch.nn.functional as F

free = (log(40) + log(39)                 # the two people
        + log(5) + 2/5 * log(5)           # the first sentence, the time of day
        + 0.76 * log(7) + 2/5 * log(7)    # a place, a thing, when they appear
        + log(5) + 1/5 * log(5)           # the middle, a feeling
        + log(6) + 1/6 * log(2))          # the last sentence
tok, model = tokenizer(), load()
total = count = 0
with torch.no_grad():
    for s in stories(300, seed=99):
        ids = torch.tensor([[0] + tok.encode(s).ids + [0]])
        total += F.cross_entropy(model(ids[:, :-1])[0], ids[0, 1:],
                                 reduction="sum").item()
        count += ids.shape[1] - 1
print(f"a perfect model: {free * 300 / count:.3f} per token")
print(f"Minnow:          {total / count:.3f} per token")
```

Whole stories, read from the start, give a lower loss than pieces cut out of the middle. And Minnow is within a hundredth of perfect. For real text nobody knows this floor, but it exists there too: **a loss that stops falling can mean that only real surprise is left.**

::: trap Judging a run by the last line only
Print the loss for held-out text too, and read samples. A training loss alone cannot tell you if the model learns the rules or [learns the text by heart](@overfitting), and no loss tells you that it writes "he" for Asha.
:::

::: exercise Break it on purpose
Every position must guess the **next** token. Change the script so that each position is asked for its **own** token. Will the loss be higher or lower than in the good run? What will the model write?
---
```python run with=train.py
code = open("train.py").read()
exec(code.replace("rows[:, 1:] ", "rows[:, :-1] "))
```
After 60 steps the loss is clearly **lower** than in the good run, because copying what you see is easier than guessing. And the model is useless: it repeats its last token for ever. A low loss proves only that the model is good at the question you asked.
:::

::: quiz The held-out loss is 0.383 after 5,000 steps and 0.382 after 20,000. What do you do?
- [ ] Train for another 100,000 steps
- [x] Stop. A better model now needs more or other data, or more weights
- [ ] Start again with a higher learning rate
---
The curve is flat. More steps on the same text cost money and bring nothing. What is left may be surprise that no model can remove.
:::

::: recap
- Training is a short loop: take text, guess, measure, find slopes, move the weights.
- Models learn common tokens first, then neighbours, then grammar, then facts far back in the text.
- Always measure on text that is kept away from training.
- There is a floor under the loss: the real surprise in the text.
:::
