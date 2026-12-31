---
title: Train every weight
lead: "Turn the storyteller into a chat model with one short loop and a few seconds of work, and count exactly how much memory each weight needs while it learns."
docs: SFT trainer (TRL 1.21) | https://raw.githubusercontent.com/huggingface/trl/v1.21.0/docs/source/sft_trainer.md; Mixed Precision Training | https://arxiv.org/abs/1710.03740
---
::: strip
```fig h=250 alt="The same question before and after tuning. Before, the model rambles on. After, it answers."
t(180, 26, 'What is the work of Asha?', {b:true, c:'sand'});
box(12, 46, 336, 70, 'er. Asha looked for the old key\nnear the hill. ...', {fill:'neg', size:14.5}); t(180, 134, 'base: goes on with a story', {size:14, c:'soft'});
box(12, 154, 336, 56, 'Asha is a baker.', {fill:'pos', b:true}); t(180, 230, 'after tuning: answers', {size:14, c:'soft'});
```
The same 217,664 numbers in the same places. Only their values moved a little.

```fig h=250 alt="Memory for one weight in FP32: 4 bytes weight, 4 bytes gradient, 8 bytes optimiser. To use the model only 4 bytes."
t(20, 30, 'to use one weight', {a:'start', size:14}); stack(20, 40, 320, 40, [['4', 4, 'neg']], {total:16});
t(20, 116, 'to train one weight', {a:'start', size:14}); stack(20, 126, 320, 40, [['weight', 4, 'neg'], ['slope', 4, 'pos'], ['two averages', 8, 'hot']], {total:16});
t(60, 190, '4', {mono:true, c:'soft'}); t(140, 190, '4', {mono:true, c:'soft'}); t(260, 190, '8 bytes', {mono:true, c:'soft'}); t(180, 228, 'training needs four times the memory', {b:true});
```
With 32-bit numbers and AdamW, each weight takes 16 bytes while it learns. This decides which GPU you need.
:::

## The whole of fine-tuning in one loop

There is no new machinery here. It is the loop of [part 3](@train-minnow), with three differences: it starts from trained weights and not from random ones, the rows are questions with answers, and the question is [masked](@data-format).

```python run type hl=14-16
import random, torch
import torch.nn.functional as F
from corpus import questions
from finetune import ask, chat, pad, score
from make_chat import HELD, SEEN, pairs
from minnow import load, tokenizer

model, tok = load(), tokenizer()                  # start from the base model
rows = [chat(tok, q, a) for q, a in pairs(SEEN)]
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
pick, q = random.Random(0), "What is the work of Asha?"
print("before:", ask(model, tok, q, 14))
for step in range(200):
    x, y = pad(pick.sample(rows, 16))             # 16 rows, questions masked
    loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
    opt.zero_grad(); loss.backward(); opt.step()
    if step in (0, 10, 50, 199):
        print(f"step {step:3}  loss {loss.item():.3f}")
print("after: ", ask(model, tok, q))
print(f"people it trained on: {score(model, tok, questions(SEEN)):.0%},"
      f" ten others: {score(model, tok, questions(HELD)):.0%}")
```

The loss falls fast: the grammar and the facts were there, and only the form was missing. After 200 steps Minnow answers every question it practised, and 28% of those about ten people it never practised. [The lesson on how much data](@data-how-much) explains that second number, which is the one to believe.

This is all that happened when a maker turned a "Base" model into an "Instruct" model, only with far more rows and then [more steps after it](@preference).

## How much memory does it take

While a weight learns, four numbers are kept for it: the weight itself, its slope (the gradient), and the two running averages that [AdamW](@optimiser) uses to choose its step. Let PyTorch count them.

```python run
import torch
from finetune import chat, train, pad
from corpus import questions
from minnow import load, tokenizer

m, tok = load(), tokenizer()
x, y = pad([chat(tok, q, a) for q, a in questions()[:16]])
opt = torch.optim.AdamW(m.parameters())
torch.nn.functional.cross_entropy(m(x).flatten(0, 1), y.flatten()).backward()
opt.step()

size = lambda ts: sum(t.nbytes for t in ts if t.dim() > 0)
weights = size(m.parameters())
slopes = size(p.grad for p in m.parameters())
averages = size(t for s in opt.state.values() for t in s.values())
n = sum(p.numel() for p in m.parameters())
for name, b in [("weights", weights), ("slopes", slopes), ("averages", averages)]:
    print(f"{name:9}{b:>10,} bytes = {b / n:.0f} per weight")
print(f"together {weights + slopes + averages:>10,} bytes")
```

For a real model, multiply. Qwen3-8B has 8.19 billion weights:

| Numbers kept in | Bytes for each weight | Qwen3-8B |
|---|---|---|
| FP32 for everything | 4 + 4 + 8 = 16 | 131 GB |
| BF16 for everything | 2 + 2 + 4 = 8 | 66 GB |
| to use it only, BF16 | 2 | 16 GB |

In **mixed precision** the weights stay in FP32 and only the calculation uses 16 bits. That is faster, but each weight still costs 16 bytes.

On top of this come the **activations**: the numbers that each layer keeps until the backward pass needs them. They grow with the batch and with the length of the rows. [Save memory](@save-memory) shows how to shrink them.

So a full training run of an 8B model does not fit on a card with 24 GB, although the model itself runs there. This is a main reason why LoRA exists, and the next lessons are about it.

::: hand Will it fit?
You want to train all weights of SmolLM3-3B (3 billion weights) in BF16, with AdamW also in BF16. Does it fit on a GPU with 24 GB?
---
3 billion x 8 bytes = 24 GB. That alone fills the card, and the activations still have to come. So no: use a card with 32 GB or more, or train a [LoRA](@lora-idea).
:::

::: trap The learning rate of the base training
A trained model stands in a good place. A large step throws it out of that place, and it forgets what it knew. Fine-tuning takes smaller steps than pretraining: TRL starts at 0.00002 for full training. Minnow is small and bears 0.001. [The settings that matter](@tuning-settings) has start values.
:::

With the TRL library, the same thing for a real model:

```python plain gpu
from trl import SFTTrainer
from datasets import load_dataset

trainer = SFTTrainer(
    model="Qwen/Qwen3-0.6B",
    train_dataset=load_dataset("trl-lib/Capybara", split="train"),
)
trainer.train()
```

::: quiz Why can a GPU that runs a model easily still be too small to train it fully?
- [ ] Training needs a larger copy of the model with more weights
- [x] Training also keeps a slope and two averages for each weight, and the activations
- [ ] Training data must be stored on the GPU
---
The number of weights stays the same. What is added is the working material of learning, about three times the size of the weights with AdamW, plus the activations.
:::

::: recap
- Full fine-tuning is the ordinary training loop, started from trained weights, on masked question-and-answer rows.
- Per weight: 16 bytes in FP32, about 8 in BF16, plus activations.
- Take small steps, or the model forgets.
:::
