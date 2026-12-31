---
title: The eight settings that matter
lead: "A training tool has over a hundred settings. You change eight of them. Here is what each one does, a safe value to begin with, and what happens when one is wrong."
docs: TRL, PEFT integration | https://raw.githubusercontent.com/huggingface/trl/v1.21.0/docs/source/peft_integration.md; LoRA Without Regret | https://thinkingmachines.ai/blog/lora/; TRL, reducing memory usage | https://raw.githubusercontent.com/huggingface/trl/v1.21.0/docs/source/reducing_memory_usage.md
---
::: strip
```fig h=250 alt="Right answers for four learning rates: 1 percent, 21 percent, 1 percent and 0 percent. Only the second rate works."
t(180, 24, 'same data, same steps, other rate', {b:true});
bars(14, 44, [['0.0001', 1, 'neg'], ['0.003', 21, 'hot'], ['0.01', 1, 'pos'], ['0.03', 0, 'pos']], {w:150, lw:74, rh:40, mono:true, fmt:v => v + '% right'});
t(180, 232, 'questions about people it never practised', {size:13, c:'soft'});
```
Minnow with LoRA, 150 steps each. One rate is far too careful, two are too wild. No other setting has this much power.

```fig h=250 alt="Four small batches of four rows are read one after another and make one step, the same as one batch of sixteen."
t(180, 24, 'a batch of 16 on a small GPU', {b:true});
for (let b = 0; b < 4; b++) { for (let r = 0; r < 4; r++) heat(b === 3 ? 1 : .45, 1, 24 + b * 84, 48 + r * 18, 60, 18); t(54 + b * 84, 140, 'part ' + (b + 1), {size:13, c:'soft'}); }
under(24, 152, 336, ''); box(110, 176, 140, 40, 'one step', {fill:'hot', b:true}); t(180, 238, '4 rows \u00d7 4 parts = 16', {size:14, c:'soft'});
```
Only four rows fit in memory at once. Read four parts, add up their gradients, then move the weights once.
:::

## Change the learning rate first

The [learning rate](@learning-rate) says how far each step moves the weights. For fine-tuning it matters more than anything else on this page. See it on Minnow. Every run starts from the same base, with the same 360 rows about thirty people. The test asks about ten other people.

```python run hl=11
import torch
from finetune import add_lora, chat, score, train
from make_chat import HELD, SEEN, pairs
from minnow import load, tokenizer

tok = tokenizer()
rows = [chat(tok, q, a) for q, a in pairs(SEEN)]
EVERY = ("q_proj", "k_proj", "v_proj", "o_proj",
         "gate_proj", "up_proj", "down_proj")

for lr in (1e-4, 3e-3, 1e-2, 3e-2):
    torch.manual_seed(0)
    m = add_lora(load(), EVERY, r=4, alpha=8)
    log = train(m, rows, 150, lr)
    print(f"rate {lr:<7} loss {sum(log[-10:]) / 10:.2f}"
          f"   new people right {score(m, tok, pairs(HELD)):.0%}")
```

Look at the third line. Its training loss is almost as low as that of the best run, and yet it answers almost nothing about new people. It learned the rows by heart and damaged what it knew before. **The training loss alone does not choose a setting.** Only questions that were kept apart do.

These rates fit Minnow. A model with billions of weights needs much smaller ones. The table has the values to begin with.

## The eight, with a value to begin with

| Setting in TRL or PEFT | What it does | Begin with |
|---|---|---|
| `learning_rate` | Size of a step | 2e-5 for all weights, 2e-4 with LoRA |
| `num_train_epochs` | How often it sees each row | 1 to 3 |
| `per_device_train_batch_size` | Rows read at once on one GPU | As many as fit |
| `gradient_accumulation_steps` | Parts that are added up before a step | So that batch × parts is 8 to 16 |
| `max_length` | Longer rows are cut here | A little above your longest row |
| `r` | Thickness of the [LoRA](@lora-idea) tables | 16 |
| `lora_alpha` | Strength of the change: it is multiplied by alpha / r | 32 |
| `target_modules` | Which layers get a LoRA | `"all-linear"` |

The two learning rates are from the TRL guide, read on 31 December 2026. Its reason for the ten times higher rate matches a study by Thinking Machines, which measured a best LoRA rate of about ten times the full rate. The same study found that LoRA works best on all layers and dislikes large batches, and TRL's guide to it says to stay below 32. The other values are common starting points, not laws.

::: trap The default rate is not the LoRA rate
`SFTConfig` starts with `learning_rate=2e-5`. That is right for training all weights. If you add a LoRA and forget this line, the tool does not warn you. It trains ten times too slowly, the loss hardly moves, and you blame your data. Also know the plain `LoraConfig()`: rank 8, alpha 8, and only some of the layers.
:::

::: hand How many steps will this take?
You have 1,000 rows. `per_device_train_batch_size=2`, `gradient_accumulation_steps=8`, `num_train_epochs=3`, one GPU. How many times do the weights move?
---
One step uses 2 × 8 = 16 rows. 1,000 / 16 = 62.5, so an epoch is 63 steps, the last one with fewer rows. Three epochs are 63 × 3 = **189 steps**.

Do this sum before every run. With 40 rows and the same settings it would be 3 steps per epoch and 9 in total: far too few to learn anything, whatever the rate.
:::

## Do not pay for empty places

Rows in one batch must have the same length, so short ones are filled up with padding. The GPU calculates the padding too.

```fig w=720 h=250 alt="Left: four rows padded to twelve places, with 21 of 48 places empty. Right: the same rows packed in three rows of twelve." cap="Packing puts several short examples in one row. Masks keep them from looking at each other."
const L = [12, 7, 5, 3], C = ['pos', 'neg', 'sand', 'hot'];
t(170, 26, 'padded', {b:true}); t(540, 26, 'packed', {b:true});
L.forEach((n, i) => { for (let j = 0; j < 12; j++) box(38 + j * 22, 46 + i * 34, 19, 26, '', {fill: j < n ? C[i] : 'n', c: j < n ? 'n' : 'soft', r:3}); });
[[0], [1, 2], [3]].forEach((g, i) => { let j = 0; g.forEach(k => { for (let u = 0; u < L[k]; u++) box(408 + (j++) * 22, 46 + i * 34, 19, 26, '', {fill: C[k], r:3}); }); for (; j < 12; j++) box(408 + j * 22, 46 + i * 34, 19, 26, '', {fill:'n', c:'soft', r:3}); });
t(170, 216, '48 places, 27 used', {c:'soft', size:14}); t(540, 216, '36 places, 27 used', {c:'soft', size:14});
```

`packing=True` does this in `SFTConfig`. TRL says it needs FlashAttention or a relative of it, because that code can keep the packed examples apart. Use it when your rows differ a lot in length. With 200 equal short rows it brings nothing. Before you choose `max_length`, measure: count the tokens of every row, and see how many you would cut.

```python run
from finetune import chat
from make_chat import SEEN, pairs
from minnow import tokenizer

tok = tokenizer()
n = sorted(len(chat(tok, q, a)[0]) for q, a in pairs(SEEN))
print("shortest", n[0], " middle", n[len(n) // 2], " longest", n[-1])
for limit in (24, 32, 40):
    cut = sum(x > limit for x in n)
    print(f"max_length {limit}: {cut} of {len(n)} rows would be cut")
```

A cut row loses its **end**, and the end is the answer. That is the part you train on.

::: idea One change at a time
Write down a result for the first settings. Then change one thing and run again. If two settings change together, you learn nothing about either.
:::

::: exercise Is a thicker LoRA better?
Keep the rate at 0.001 and try rank 1, 4 and 16, with alpha = 2 × rank. Count the weights that learn.
---
```python run
import torch
from finetune import add_lora, chat, score, train
from make_chat import HELD, SEEN, pairs
from minnow import load, tokenizer

tok = tokenizer()
rows = [chat(tok, q, a) for q, a in pairs(SEEN)]
EVERY = ("q_proj", "k_proj", "v_proj", "o_proj",
         "gate_proj", "up_proj", "down_proj")
for r in (1, 4, 16):
    torch.manual_seed(0)
    m = add_lora(load(), EVERY, r=r, alpha=2 * r)
    n = sum(p.numel() for p in m.parameters() if p.requires_grad)
    train(m, rows, 150, 1e-3)
    print(f"rank {r:2}: {n:6,} weights learn,"
          f" new people right {score(m, tok, pairs(HELD)):.0%}")
```
Here more rank helped. But 16 is a quarter of Minnow's width of 64, so this "thin" table is not thin at all. In a model with a width of 4,096, rank 16 is really thin, and it is often enough for a few thousand rows.
:::

::: quiz Your LoRA run on a 3B model ends with almost the same loss as it began. All settings are defaults. What do you change first?
- [ ] The rank, from 8 to 256
- [x] The learning rate, from 2e-5 to 2e-4
- [ ] The number of epochs, from 3 to 30
---
The default rate is meant for training all weights. LoRA usually needs about ten times more. More epochs at a rate that is too low cost ten times the money and hide the cause.
:::

::: recap
- The learning rate comes first: about 2e-5 for all weights, about 2e-4 with LoRA.
- Batch × accumulation × GPUs is the real batch. Rows / batch × epochs is the number of steps.
- `max_length` cuts the end of a row, which is the answer. Count tokens before you set it.
- Choose with questions that were kept apart, not with the training loss.
:::
