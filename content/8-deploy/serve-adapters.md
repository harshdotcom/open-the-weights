---
title: One base model, many tuned versions
lead: "Ten customers with ten LoRA adapters do not need ten GPUs. You put two adapters and the plain model into one pass, and each answer comes out in its own style."
docs: vLLM, LoRA adapters | https://raw.githubusercontent.com/vllm-project/vllm/v0.36.0/docs/features/lora.md; S-LoRA, serving thousands of adapters | https://arxiv.org/abs/2311.03285
---
::: strip
```fig h=250 alt="One large block of base weights with three thin adapters beside it, used by three customers."
box(120, 40, 100, 160, 'base', {fill:'neg', b:true, sub:'shared'}); const N = ['shop', 'clinic', 'school'];
N.forEach((s, i) => { const y = 48 + i * 52; dot(30, y + 20, 9, 'sand'); t(30, y + 46, s, {size:13, c:'sand'}); arrow([44, y + 20], [116, y + 20], {c:'sand'}); box(232, y + 4, 14, 34, '', {fill:'pos'}); arrow([250, y + 20], [312, y + 20], {c:'pos'}); });
t(240, 222, 'thin adapters', {c:'pos', size:14}); t(170, 222, '', {}); t(332, 26, '', {}); t(325, 74, '', {});
```
One heavy base in the memory, one thin adapter for each customer.

```fig h=250 alt="Memory for 100 tuned versions of Qwen3-8B: 1,638 GB as separate models, 18 GB as one base with 100 adapters."
t(180, 28, '100 versions of an 8B model', {b:true});
t(20, 72, '100 full models', {a:'start', size:14}); stack(20, 82, 320, 40, [['1,638 GB', 1638, 'neg']]);
t(20, 162, 'one base + 100 adapters', {a:'start', size:14}); stack(20, 172, 3.5, 40, [['', 18, 'pos']]); t(34, 198, '18 GB', {a:'start', size:14, c:'pos'});
```
Drawn to scale. The small bar is not a mistake.
:::

## The sum behind it

A [LoRA adapter](@lora-idea) keeps the big table and adds two thin ones. So a server can load the big tables once and keep a pile of thin ones beside them. For Qwen3-8B with rank 16 on the query and value tables, in 16 bits:

```python run type
layers, wide, rank = 36, 4096, 16
q_out, v_out = 32 * 128, 8 * 128             # rows of the two tables

numbers = layers * (rank * (wide + q_out) + rank * (wide + v_out))
adapter = numbers * 2 / 1e6                  # MB in 16 bits
print(f"one adapter: {numbers:,} numbers, {adapter:.1f} MB")
print(f"100 merged models:   {100 * 16.38:7,.0f} GB")
print(f"base + 100 adapters: {16.38 + 100 * adapter / 1000:7.1f} GB")
```

## Two adapters for Minnow

One customer wants the bare fact, a single word. Another wants the full sentence and a "Thank you." Each adapter learns only its own style, from the same 120 questions.

```python run file=styles.py
import torch
from corpus import questions
from finetune import add_lora, ask, chat, score, train
from make_chat import SEEN
from minnow import load, tokenizer

tok = tokenizer()
PARTS = ("q_proj", "v_proj", "up_proj", "down_proj")

def word(a): return a.rstrip(".").split()[-1]
def thanks(a): return a + " Thank you."

def adapter(style, steps, lr):
    torch.manual_seed(0)
    m = add_lora(load("minnow-chat"), PARTS, r=4)
    train(m, [chat(tok, q, style(a)) for q, a in questions(SEEN)], steps, lr)
    return m

if __name__ == "__main__":
    for style, steps, lr in ((word, 250, 3e-3), (thanks, 150, 5e-3)):
        m = adapter(style, steps, lr)
        n = sum(p.numel() for p in m.parameters() if p.requires_grad)
        good = score(m, tok, [(q, style(a)) for q, a in questions(SEEN)])
        print(f"{style.__name__:7} {n:,} numbers, {good:.0%} right:",
              ask(m, tok, "What is the work of Zoya?"))
```

The full sentence is learned for all 120 questions, the single word for 92% of them. That took 11,264 numbers for each style, beside 217,664 in the base. In Minnow an adapter is 5% of the model. In a large model it is far less than 1%.

## Both in the same pass

Now the trick that makes it cheap. In one batch, every row goes through the **same** big table. Only the small addition is different: row 0 takes no adapter, row 1 takes the first, row 2 the second.

```python run with=styles.py hl=14
import torch, torch.nn as nn
from finetune import END, LoRA, ask, chat
from minnow import load
from styles import adapter, thanks, tok, word

class Many(nn.Module):                  # one big layer, a pile of thin ones
    def __init__(self, layer, thin):
        super().__init__()
        self.layer, self.scale = layer, thin[0].scale
        none = torch.zeros_like
        self.A = torch.stack([none(thin[0].A)] + [t.A.data for t in thin])
        self.B = torch.stack([none(thin[0].B)] + [t.B.data for t in thin])
    def forward(self, x):                    # row i of the batch: adapter i
        return self.layer(x) + x @ self.A.mT @ self.B.mT * self.scale

base = load("minnow-chat")
tuned = [adapter(word, 250, 3e-3), adapter(thanks, 150, 5e-3)]
for i, block in enumerate(base.model.layers):
    for part in ("self_attn", "mlp"):
        for name, layer in list(getattr(block, part).named_children()):
            thin = [getattr(getattr(t.model.layers[i], part), name)
                    for t in tuned]
            if isinstance(thin[0], LoRA):
                setattr(getattr(block, part), name, Many(layer, thin))

q = "Which animal does Kabir have?"
new, cache = torch.tensor([chat(tok, q)] * 3), base.empty_cache()
said = [[], [], []]
with torch.no_grad():
    for _ in range(24):
        new = base(new, cache)[:, -1].argmax(-1, keepdim=True)
        for row, t in zip(said, new[:, 0].tolist()):
            row.append(t)
for name, row in zip(("base", "word", "thanks"), said):
    print(f"{name:7}", tok.decode(row[:row.index(END)]).strip())
print("alone: ", ask(tuned[0], tok, q), "|", ask(tuned[1], tok, q))
```

Three styles, one pass, and the same words as when each tuned model runs alone. A server does this with hundreds of adapters. The [S-LoRA paper](https://arxiv.org/abs/2311.03285) reports thousands of adapters on one system, with the ones that are not needed waiting in normal memory.

## With vLLM

You name the adapters at the start. Each one then looks like a model of its own:

```sh plain gpu
$ vllm serve meta-llama/Llama-3.2-3B-Instruct --enable-lora \
    --lora-modules sql-lora=jeeejeee/llama32-3b-text2sql-spider
```

A request chooses with `"model": "sql-lora"`, or takes the base with its normal name. `--max-loras` says how many different adapters may be in one batch (only 1 if you do not set it, so raise it), `--max-lora-rank` how thick they may be, and `--max-cpu-loras` how many wait in the memory of the computer.

::: idea Merge or keep apart?
One tuned model, used all the time: [merge it](@merge-export), it runs exactly like the base. Several versions, each used a little: keep them apart and share the base.
:::

::: trap An adapter fits only its own base
An adapter is a correction to exact numbers. On another model, even a newer version of the same family, it either does not load, because the shapes differ, or it loads and answers badly, without an error. Write the name and version of the base beside every adapter.
:::

::: exercise What does sharing cost?
For each token, the extra work of an adapter is about `rank x (in + out)` products, beside `in x out` for the table itself. How much is it for the query table of Qwen3-8B with rank 16? And with rank 256?
---
```python run
for rank in (16, 256):
    extra = rank * (4096 + 4096) / (4096 * 4096)
    print(f"rank {rank:3}: {extra:.1%} more work in this table")
```
Small ranks are nearly free. With large ranks the saving shrinks, and so does the number of adapters that fit in memory.
:::

::: quiz Forty schools each want the same 8B model with their own style, and each asks a few questions an hour. What do you run?
- [ ] Forty small GPUs, one for each school
- [x] One server with the base and forty adapters
- [ ] One model trained on the data of all forty schools
---
Forty nearly idle GPUs are the most expensive answer. Mixing the data gives one style for all, and can show the text of one school to another. Adapters keep the data apart and share the GPU.
:::

::: recap
- The base is loaded once. Each version costs only its thin tables, megabytes and not gigabytes.
- In one batch, all rows share the big product, and each adds its own small one.
- In vLLM, an adapter has a name and is chosen like a model.
- One busy version: merge. Many quiet versions: adapters.
:::
