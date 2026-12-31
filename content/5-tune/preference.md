---
title: This answer, not that one
lead: "Some things are easier to compare than to write. Show the model two answers and say which is better, and it shifts towards the better kind. The method is called DPO, and its core is six lines."
docs: Direct Preference Optimization | https://arxiv.org/abs/2305.18290; TRL, DPO trainer | https://raw.githubusercontent.com/huggingface/trl/v1.21.0/docs/source/dpo_trainer.md
---
::: strip
```fig h=260 alt="One question with two answers. The better answer becomes more probable, the other less probable."
box(60, 16, 240, 40, 'Which animal does Dev have?', {fill:'sand', size:15});
box(20, 96, 150, 54, 'Dev has a\nblack crow.', {fill:'pos', size:15}); box(190, 96, 150, 54, 'a black crow.', {size:15});
t(95, 86, 'chosen', {size:13, c:'pos'}); t(265, 86, 'rejected', {size:13, c:'soft'});
arrow([95, 214], [95, 160], {c:'pos', sw:3}); arrow([265, 160], [265, 214], {c:'neg', sw:3});
t(95, 240, 'more probable', {size:14}); t(265, 240, 'less probable', {size:14});
```
One row of data is a question with two answers. Both may be right. One is **better** in the way you want.

```fig h=260 alt="During forty steps the log probability of the chosen answers stays near zero while that of the rejected answers falls to about minus twenty-one."
plot(52, 38, 280, 160, [{p:[[0,-1.2],[10,-.4],[20,-.2],[30,-.3],[39,-.6]], c:'pos', dots:true, label:'chosen', at:3, ly:22}, {p:[[0,-1.5],[10,-3.4],[20,-7.6],[30,-12],[39,-20.8]], c:'neg', dots:true, label:'rejected', at:3, ly:16, lx:-12}], {x0:0, x1:40, y0:-22, y1:0, yt:[[0,'0'],[-10,'\u221210'],[-20,'\u221220']], xt:[[0],[20],[40]], xl:'steps', yl:'log probability of the whole answer'});
```
Minnow in 40 steps of DPO, measured. Most of the work is done by pushing the rejected answers **down**.
:::

## When there is no single right answer

[Instruction rows](@data-kinds) say: write exactly this. That works for facts and forms. But what is the ideal text of a polite refusal, or of a clear summary? You may not be able to write it, yet you see at once which of two versions is better.

Such pairs are called **preference data**. Good sources are close at hand:

- Let your model answer the same question twice, and mark the better one.
- Take answers that your team corrected. The corrected text is chosen, the first draft is rejected.
- Let a stronger model compare, then check a sample yourself. Its [licence](@licences) must allow this use.

The first two have a hidden advantage: both answers sound like your own model. You will see at the end why that matters.

## The idea in words, then in numbers

**Direct Preference Optimization (DPO)** keeps a frozen copy of the model from before training. For each pair it asks: is the chosen answer now further ahead of the rejected one than it was in the frozen copy? If yes, the loss is small. If not, it is large.

```text
loss = −log( σ( β × (gap now − gap in the frozen copy) ) )
```

The gap is the log probability of the chosen answer minus that of the rejected one. σ squeezes any number between 0 and 1. β says how much a wider gap counts: with a large β the model is satisfied early and stays closer to the frozen copy.

::: hand One pair
In the frozen copy the gap is 0.4. After some steps it is 7.4. β is 0.1. What was the loss at the start, and what is it now?
---
At the start both gaps are the same: 0.1 × 0 = 0, and σ(0) = 0.5. The loss is −log 0.5 = **0.69**. Every DPO run begins at this number.

Now: 0.1 × (7.4 − 0.4) = 0.7, and σ(0.7) = 0.67. The loss is −log 0.67 = **0.40**.
:::

## Teach Minnow a preference

First we need a model that does both. We train `minnow-chat` a little on full answers ("Dev has a black crow.") and on bare ones ("a black crow."). Then the preference data says: full sentences are better. No row says anything about the ten held-out people.

```python run file=dpo.py hl=23-28
import copy, random
import torch
import torch.nn.functional as F
from corpus import questions
from finetune import ask, chat, pad, train
from make_chat import HELD, SEEN
from minnow import load, tokenizer

tok = tokenizer()
bare = lambda a: " ".join(a.split()[2:])
qs = questions(SEEN)

def logp(m, rows):
    """Log probability of each whole answer."""
    x, y = pad(rows)
    each = m(x).log_softmax(-1).gather(-1, y.clamp(min=0)[..., None])[..., 0]
    return (each * (y != -100)).sum(-1)

def dpo(m, good, bad, steps=40, lr=1e-4, beta=0.1):
    frozen, r = copy.deepcopy(m), random.Random(0)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0)
    for s in range(steps):
        pick = r.sample(range(len(good)), 16)
        g, b = [good[i] for i in pick], [bad[i] for i in pick]
        with torch.no_grad():
            before = logp(frozen, g) - logp(frozen, b)
        up, down = logp(m, g), logp(m, b)
        loss = -F.logsigmoid(beta * (up - down - before)).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if s % 10 == 0 or s == steps - 1:
            print(f"step {s:2}  loss {loss.item():.2f}  chosen "
                  f"{up.mean().item():.1f}  rejected {down.mean().item():.1f}")

def report(name, m):
    test, full, right = questions(HELD), 0, 0
    for q, a in test:
        right += ask(m, tok, q) in (a, bare(a))
        for seed in range(3):               # three answers with some chance
            full += a.split()[1] in ask(m, tok, q, temperature=1.0, seed=seed)
    print(f"{name}: full sentences {full / len(test) / 3:.0%},"
          f" right {right / len(test):.0%}")

if __name__ == "__main__":
    m = load("minnow-chat")
    train(m, [chat(tok, q, x) for q, a in qs for x in (a, bare(a))], 100)
    report("before", m)
    dpo(m, [chat(tok, q, a) for q, a in qs],
        [chat(tok, q, bare(a)) for q, a in qs])
    report("after ", m)
```

Full sentences went from a quarter of the sampled answers to nine out of ten, also for people that no pair mentioned. The model learned a **manner**, not a list.

Right answers rose only from 22% to 30%. DPO chose between ways to say something. It did not teach Minnow which animal belongs to whom, because no pair was about that. Look at the last two columns too. They are logarithms: −1.2 means a probability of about 30%, and −0.6 about 55%. So the chosen answers became somewhat more probable. The rejected ones fell from 22% (−1.5) to about one in a billion (−20.8).

::: idea Order of work
First show, then compare. SFT teaches what an answer looks like. DPO then moves the model between answers it can already give.
:::

## The same with a real model

```python plain gpu
from peft import LoraConfig
from trl import DPOConfig, DPOTrainer

trainer = DPOTrainer(
    model="my-sft-model",                   # tuned on examples first
    args=DPOConfig(output_dir="dpo", beta=0.1, learning_rate=5e-6),
    train_dataset=pairs,       # columns: prompt, chosen, rejected
    peft_config=LoraConfig(r=16, lora_alpha=32, target_modules="all-linear"),
)
trainer.train()
```

The rate is far lower than for SFT. TRL's guide (read on 31 December 2026) gives 5e-6 with LoRA and 5e-7 for all weights. The original paper reports that this plain loss did as well as or better than the older route in its tests: train a second model that gives marks, then use reinforcement learning. That older route is called **RLHF**.

::: exercise What if both answers sound foreign?
`minnow-chat` never gives a bare answer. Prefer the bare one anyway, start directly from `minnow-chat`, and look at four answers.
---
```python run with=dpo.py
from dpo import ask, bare, chat, dpo, load, qs, questions, report, tok

m = load("minnow-chat")
report("before", m)
dpo(m, [chat(tok, q, bare(a)) for q, a in qs],
    [chat(tok, q, a) for q, a in qs])
report("after ", m)
for q, a in questions(["Dev"]):
    print(q, "->", ask(m, tok, q))
```
It breaks. At the start the chosen answers had a log probability of −33.6: Minnow would almost never say them. DPO closed the gap from both sides, and the probability that left the full sentences went to **other** strings: sentences whose first letters are missing, such as "avi is a fisherman." The loss was the lowest of the whole lesson, 0.07, and not one answer is right.
:::

::: trap A lower DPO loss is not a better model
The loss only looks at the gap. It falls when the rejected answer becomes less probable, even if the chosen one does too. Watch both columns. If `chosen` falls for many steps, stop: the probability is moving to a third kind of answer that nobody has looked at.
:::

::: quiz You have 300 support answers that a colleague improved by hand, with the drafts your model wrote. How do you use them?
- [ ] Only the improved ones can be used, drafts are worthless
- [x] As pairs: improved is chosen, the draft is rejected
- [ ] As pairs, but only if the draft contained a false fact
---
Both texts start from the same question and the draft is in the model's own voice. That is the best kind of pair. You can also use the improved answers alone as ordinary examples first.
:::

::: recap
- Preference data is a question, a chosen answer and a rejected one.
- DPO widens the gap between the two, compared with a frozen copy. Its loss begins at 0.69.
- It changes which kind of answer comes out, not what the model knows.
- Tune on examples first, so that the model can already give the chosen kind.
:::
