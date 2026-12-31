---
title: Every way to change a weight
lead: "With an open-weight model the file is yours to change. Here are the ways to do it, what each one needs, and what it moves."
docs: LoRA (paper) | https://arxiv.org/abs/2106.09685; TRL trainers and their data | https://raw.githubusercontent.com/huggingface/trl/v1.21.0/docs/source/dataset_formats.md; Editing Models with Task Arithmetic | https://arxiv.org/abs/2212.04089
---
::: strip
```fig w=720 h=250 alt="Five small tables of weights. By hand one cell changes, full training changes all, LoRA leaves the table and adds two thin ones, quantising rounds all, pruning sets some to zero."
const seed = [3,-5,2,7,-2,-6,4,1,5,-3,6,-1,-4,2,-7,3,1,-2,-3,5,4,-6,2,-1,6,1,-5,3,-2,4], base = range(5, r => range(5, c => seed[r * 5 + c] / 9));
const G = (x, m, a, b, hl) => { grid(x, 60, m, {cell:20, max:1, hl}); t(x + 50, 38, a, {b:true, size:14.5}); t(x + 50, 188, b, {size:13, c:'soft'}); };
G(24, base.map((r, i) => r.map((v, j) => i === 1 && j === 2 ? 1 : v)), 'by hand', 'a few weights,\nchosen by you', [[1, 2]]);
G(164, base.map((r, i) => r.map((v, j) => v + [.22, -.2, .15, -.25, .2][(i * 2 + j) % 5])), 'full training', 'every weight\na little', range(25, i => [Math.floor(i / 5), i % 5]));
G(304, base, 'LoRA', 'the table stays,\ntwo thin ones learn'); grid(412, 60, range(5, i => [[.8, -.5, .6, -.9, .4][i]]), {cell:20, max:1, hl:range(5, i => [i, 0])}); grid(304, 163, [[.7, -.6, .9, -.4, .5]], {cw:20, ch:10, max:1, hl:range(5, i => [0, i])});
G(464, base.map(r => r.map(v => Math.sign(v) * (Math.abs(v) > .4 ? .7 : .25))), 'quantise', 'every weight\nrounded', range(25, i => [Math.floor(i / 5), i % 5]));
G(604, base.map(r => r.map(v => Math.abs(v) < .3 ? null : v)), 'prune', 'the small ones\nremoved', base.flatMap((r, i) => r.map((v, j) => [Math.abs(v), i, j])).filter(q => q[0] < .3).map(q => [q[1], q[2]]));
```
One table of a model, treated in five ways. Yellow frames mark what was changed.

```fig h=250 alt="Closed model: you send text and get text. Open-weight model: the file is on your disk and you can write to it."
t(90, 28, 'closed', {b:true}); t(270, 28, 'open-weight', {b:true}); line(180, 16, 180, 236, {c:'line'});
box(36, 48, 108, 58, 'the weights', {fill:'card', sub:'their computer', dash:true}); arrow([70, 158], [70, 110], {}); arrow([110, 110], [110, 158], {}); t(90, 178, 'text in, text out', {size:14}); t(90, 214, 'you cannot\nwrite to them', {size:14, c:'soft'});
box(216, 48, 108, 58, 'the weights', {fill:'neg', sub:'your disk'}); arrow([270, 158], [270, 110], {c:'pos'}); t(270, 178, 'your changes', {size:14, c:'pos'}); t(270, 214, 'save, copy,\nshare the result', {size:14, c:'soft'});
```
This is what "open weight" gives you. You do not need the maker's training data for any of it.
:::

## Can you change it at all?

A weight is a number in a file. If you have the file, you can change the number. That is the whole answer to "how can we change the weights of a model?". Everything else is about **which** numbers, and by **how much**.

- **A closed model** runs on its maker's computers. You never hold the file. Some makers sell tuning as a service: you send examples, they change a copy, and it stays with them. They can also stop. OpenAI's pages (copies of 8 and 12 December 2026) say its tuning is closed to new users, and the last day for new training jobs was 15 December 2026.
- **An open-weight model** is a download. You can train it further, edit it, mix it and save it. The original training data is often not public, and you do not need it: you bring your own.
- **The licence** still decides what you may do with the changed model. Read [What each licence allows](@licences) before you publish or sell one.

## The map

| Way | What you need | What moves |
|---|---|---|
| [Edit by hand](@edit-by-hand) | an idea, no data | the weights you pick |
| [Continue pretraining](@new-knowledge) | much plain text | all of them |
| [Full fine-tuning](@full-tuning) (SFT) | example answers | all of them |
| [LoRA](@lora-idea), [QLoRA](@qlora) | the same example answers | small added tables only |
| [Preferences](@preference) (DPO) | pairs: better and worse answer | all, or a LoRA |
| [Rewards](@rewards) (RL) | questions and a program that checks answers | all, or a LoRA |
| [Distilling](@distil) | a stronger model as teacher | all of a small student |
| [Merging](@merge-export) | two or more tuned copies | an average, no training |
| [Quantising](@fewer-bits) | nothing, or a little sample text | nearly all are rounded |
| Pruning | a rule for "not needed" | some become zero |

SFT means supervised fine-tuning: you show the right answer, and the model learns to give it. For most people it is the first and often the only way they need, done with LoRA.

The last two lines are for making a model smaller. They do not teach it anything. A pruned weight saves room only if whole rows are taken out, or if the file and the program skip the zeros.

## Look at a real change

You have both files of Minnow, before and after fine-tuning. Compare them, weight by weight.

```python run
import torch
from minnow import load

before = torch.cat([p.flatten() for p in load().parameters()])
after = torch.cat([p.flatten() for p in load("minnow-chat").parameters()])
move = after - before

print(f"weights:             {len(before):,}")
print(f"changed:             {(move != 0).sum():,}")
print(f"average size before: {before.abs().mean():.3f}")
print(f"average move:        {move.abs().mean():.3f}")
print(f"moved by over 0.1:   {(move.abs() > 0.1).float().mean():.1%}")
```

Full training touched every number, and most only slightly. The village, the names and the grammar are still in there. What is new is spread over all 217,664 weights. No single weight holds "answer questions".

::: trap "The model learns while I chat with it"
It does not. During a chat the weights are only read. What it seems to remember is the earlier text, which is sent again each time. When the chat ends, the file on disk is exactly what it was.
:::

::: quiz You download an open-weight model. Its maker did not publish the training data. Can you fine-tune it?
- [ ] No, training needs the original data
- [x] Yes, with your own examples
- [ ] Only if the maker runs the training for you
---
Training goes on from the weights as they are. What the maker's data did is already inside them. You add your examples, and you keep to the licence.
:::

::: recap
- Holding the file is what lets you change a model. A closed model gives you only text.
- By hand, by training, by mixing, by rounding: each way moves different weights and needs different material.
- For a first project: example answers, trained with LoRA.
:::
