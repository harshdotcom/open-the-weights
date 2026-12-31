---
title: A small model learns from a large one
lead: "A big model costs too much to run for every request. Let it teach a small one. A student with a fifth of Minnow's weights learns more from its teacher's doubts than from the texts alone."
docs: Distilling the Knowledge in a Neural Network | https://arxiv.org/abs/1503.02531; TRL, distillation trainer | https://raw.githubusercontent.com/huggingface/trl/v1.21.0/docs/source/distillation_trainer.md
---
::: strip
```fig h=280 alt="After One morning, Asha went to the: the text says well with certainty; the teacher gives seven places about equal probability."
t(180, 22, 'One morning, Asha went to the ...', {b:true, c:'sand', size:14.5});
const T = R.next['One morning, Asha went to the'].slice(0, 7);
t(136, 48, 'the text says', {size:13, c:'soft'}); t(284, 48, 'the teacher says', {size:13, c:'soft'});
T.forEach(([w, p], i) => { const y = 58 + i * 28, on = w === ' well'; t(76, y + 17, w.trim(), {a:'end', size:14, mono:true}); box(86, y + 3, on ? 100 : 2, 19, on ? '100%' : '', {fill: on ? 'pos' : 'soft', r:3, size:13, mono:true}); box(250, y + 3, p * 100, 19, '', {fill:'neg', r:3}); t(258 + p * 100, y + 17, Math.round(p * 100) + '%', {a:'start', size:13, mono:true, c:'soft'}); });
t(180, 270, 'one answer, or seven with their chances', {size:13.5});
```
One story says "well". The teacher has read 40,000 stories and knows that seven places are possible ("old" begins "old bridge"). That is far more to learn from.

```fig h=280 alt="Held-out loss of the student: 1.22 when trained on the texts, 1.04 when trained on the teacher's probabilities; the teacher has 0.32."
minnow(66, 52, 1.5, {c:'neg'}); minnow(292, 56, .7, {c:'pos'}); arrow([122, 54], [262, 56], {label:'teaches'});
t(66, 96, '217,664 weights', {size:13, c:'soft'}); t(292, 96, '39,584 weights', {size:13, c:'soft'});
bars(6, 118, [['from the texts', 1.22, 'pos'], ['from the teacher', 1.04, 'hot'], ['(the teacher)', .32, 'neg']], {w:150, lw:126, rh:40, fmt:v => v.toFixed(2)});
t(180, 262, 'loss on new stories, lower is better', {size:13, c:'soft'});
```
The same small student, the same 100 stories, the same number of steps. Only the target is different.
:::

## Doubt is information

In normal training each position has one right token, the one in the text. The loss says: all other tokens are equally wrong. But after "went to the", the word "hill" is a fine choice and "duck" is not. One text cannot show that. A trained model can, because its [probabilities](@softmax) hold what it learned from all its texts.

**Distillation** uses this. A large model, the **teacher**, reads a text and gives its probabilities for every position. A small one, the **student**, is trained to give the same probabilities. These targets are called **soft labels**.

```python run hl=23-25
import random
import torch
import torch.nn.functional as F
from corpus import stories
from finetune import pad
from minnow import Minnow, load, say, tokenizer

tok, teacher = tokenizer(), load()
as_row = lambda s: ([0] + tok.encode(s).ids + [0],) * 2
few = [as_row(s) for s in stories(100, 5)]
fresh = pad([as_row(s) for s in stories(200, 999)])

def student(soft, steps=300):
    torch.manual_seed(0)
    s = Minnow(hidden_size=32, num_hidden_layers=2, intermediate_size=88,
               num_attention_heads=2, num_key_value_heads=1)
    opt, r = torch.optim.AdamW(s.parameters(), lr=3e-3), random.Random(0)
    for _ in range(steps):
        x, y = pad(r.sample(few, 16))
        real = y != -100                              # not the padding
        guess = s(x)[real].log_softmax(-1)
        with torch.no_grad():
            chances = teacher(x)[real].softmax(-1)
        loss = (-(chances * guess).sum(-1).mean() if soft
                else F.nll_loss(guess, y[real]))
        opt.zero_grad(); loss.backward(); opt.step()
    return s

for soft in (False, True):
    s = student(soft)
    x, y = fresh
    with torch.no_grad():
        loss = F.cross_entropy(s(x).flatten(0, 1), y.flatten()).item()
    print("from the teacher:" if soft else "from the texts:  ",
          f"loss on new stories {loss:.2f}")
    print("  ", say(s, tok, "One morning, Asha", 30))
print(f"weights: {sum(p.numel() for p in s.parameters()):,}")
```

The student that saw only the texts has a loss of 1.22. With the teacher's probabilities it reaches 1.04, from the same hundred stories. It is still far behind the teacher. A model with a fifth of the weights cannot hold everything.

::: idea Size decides the ceiling, the teacher decides the speed
Distillation gets a small model closer to its own limit with less data. It does not lift that limit.
:::

## Three ways to do it with real models

1. **Copy the answers.** The teacher answers your prompts, you check the answers, and the student is tuned on them as [ordinary examples](@data-make). This works with any two models, also when you can only reach the teacher through an API. Many models that are called "distilled" are made like this.
2. **Copy the probabilities.** This is what you did above. You need the teacher's weights, and both models should have the same [tokenizer](@tokens), or the lists of probabilities do not match.
3. **Correct the student's own writing.** The student writes, the teacher gives its probabilities for **that** text. So the student is corrected exactly where it goes wrong. TRL's trainer works this way.

```python plain gpu
from datasets import load_dataset
from trl import DistillationTrainer

trainer = DistillationTrainer(
    model="Qwen/Qwen2.5-0.5B-Instruct",
    teacher_model="Qwen/Qwen2.5-1.5B-Instruct",
    train_dataset=load_dataset("trl-lib/ultrafeedback-prompt", split="train"),
)
trainer.train()                            # the data needs prompts only
```

This is worth it when one narrow task runs very often. Suppose a 70B model sorts support mail well, and an 8B student reaches almost the same score on your test. Then each mail reads about a ninth of the weights, and the student fits on one ordinary GPU.

## May you do this?

A teacher's outputs come with rules. Read them before you make the first example. From the licence texts, read on 31 December 2026:

| Teacher | What it says about learning from it |
|---|---|
| Apache 2.0 or MIT models | No special rule |
| Llama 4 | A model you share that was trained with Llama or its outputs must have a name that begins with "Llama" |
| Gemma 1 to 3n | A model distilled from it, or trained on its synthetic data to perform like it, stays under Gemma's terms |
| Gemma 4 | Apache 2.0 |
| Krutrim Community 1.0 | Bans building competing products |

For a closed model behind an API, look in its terms for words like "competing models" before you use its answers for training. More in [What a licence allows](@licences).

::: trap The student also copies mistakes
Whatever the teacher gets wrong, the student learns with the same confidence. And if generation after generation learns only from model output, rare things disappear: the **model collapse** found in a [2023 study](https://arxiv.org/abs/2305.17493). A [later one](https://arxiv.org/abs/2404.01413) found that this is avoided when synthetic data is **added** to real data and does not replace it. So check a sample of the teacher's answers by hand, and keep real examples in the mix.
:::

::: hand What is a soft label worth?
At one position the teacher says hill 0.5, well 0.5. The student says hill 0.9, well 0.1. The text happens to say "hill". What loss does the text give, and what loss does the teacher give?
---
From the text: −log 0.9 = **0.11**. Almost nothing to learn: the student looks good.

From the teacher: −(0.5 × log 0.9 + 0.5 × log 0.1) = 0.05 + 1.15 = **1.20**. The lowest possible value here is 0.69, so there is a clear push: "well" is just as likely, give it more.
:::

::: exercise Let the teacher write the lessons
Way 1: let Minnow write 150 stories of its own (temperature 1), add them to the 100 real ones, and train the same student on the texts alone. Does it beat 1.22?
---
```python run
import random
import torch
import torch.nn.functional as F
from corpus import stories
from finetune import pad
from minnow import Minnow, load, tokenizer

tok, teacher = tokenizer(), load()
rows = [([0] + tok.encode(s).ids + [0],) * 2 for s in stories(100, 5)]
for i in range(150):
    ids = teacher.write([0], 90, temperature=1.0, seed=i) + [0]
    rows.append((ids, ids))

torch.manual_seed(0)
s = Minnow(hidden_size=32, num_hidden_layers=2, intermediate_size=88,
           num_attention_heads=2, num_key_value_heads=1)
opt, r = torch.optim.AdamW(s.parameters(), lr=3e-3), random.Random(0)
for _ in range(300):
    x, y = pad(r.sample(rows, 16))
    loss = F.cross_entropy(s(x).flatten(0, 1), y.flatten())
    opt.zero_grad(); loss.backward(); opt.step()
x, y = pad([([0] + tok.encode(t).ids + [0],) * 2 for t in stories(200, 999)])
with torch.no_grad():
    held = F.cross_entropy(s(x).flatten(0, 1), y.flatten()).item()
print(f"100 real + 150 written by the teacher: {held:.2f}")
```
Yes, clearly: 0.85. The teacher can write as many new stories as you like, and each one shows another possible way to go on. This is one reason why copying answers is so common. Its price is the teacher's time, and the danger is that nobody reads what it wrote.
:::

::: quiz You want to teach a 3B model from a large open model with a different tokenizer. Which way works directly?
- [x] Let the large one write answers and tune the small one on them
- [ ] Copy its probabilities token by token
- [ ] Copy its first ten layers into the small model
---
Probabilities belong to one vocabulary. With another tokenizer, token 512 means something else. Text works between any two models.
:::

::: recap
- A teacher's probabilities show all good answers with their chances, a text shows one.
- Three ways: copy answers, copy probabilities, or correct the student's own writing.
- The student stays limited by its size. Use it for a narrow task that runs often.
- Read the teacher's licence first, check its answers, keep real data in the mix.
:::
