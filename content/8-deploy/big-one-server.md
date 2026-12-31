---
title: One model on eight GPUs
lead: "When a model is too large for one card, you cut every table and give each GPU a part. You cut Minnow in two halves, get the same text, and learn which switch does it in vLLM."
docs: vLLM, parallelism and scaling | https://raw.githubusercontent.com/vllm-project/vllm/v0.36.0/docs/serving/parallelism_scaling.md; Megatron-LM, splitting layers across GPUs | https://arxiv.org/abs/1909.08053
---
::: strip
```fig h=250 alt="A whale is too large for one GPU, but its tables cut in four parts fit on four."
whale(96, 64, .72); t(262, 58, '210 GB', {b:true, size:18}); t(262, 80, 'of weights', {size:14, c:'soft'});
for (let i = 0; i < 4; i++) { chip(18 + i * 83, 128, 74, 58, {nx:4, ny:4, hbm:3}); arrow([96 + i * 4, 98], [55 + i * 83, 124], {c:'neg'}); t(55 + i * 83, 206, '52.5', {size:14, mono:true, c:'neg'}); }
t(180, 234, 'GB on each of four 80 GB cards', {size:14, c:'soft'});
```
Sarvam 105B in 16 bits, on four cards. Each card holds a quarter of **every** table, not a quarter of the layers.

```fig h=250 alt="A table cut into a left and a right half. Each GPU multiplies its half. The two results are added."
t(96, 26, 'GPU 1', {c:'hot', size:14}); t(264, 26, 'GPU 2', {c:'hot', size:14});
grid(66, 36, [[1, 2], [0, 1]], {cell:30, show:0, max:4}); grid(66, 108, [[2, 1]], {cell:30, show:0, max:4}); grid(234, 36, [[0, 1], [3, -1]], {cell:30, show:0, max:4}); grid(234, 108, [[1, 3]], {cell:30, show:0, max:4});
t(52, 71, 'table', {a:'end', size:13, c:'soft'}); t(52, 128, 'input', {a:'end', size:13, c:'soft'});
grid(81, 164, [[4], [1]], {cell:28, show:0, max:7}); grid(249, 164, [[3], [0]], {cell:28, show:0, max:7}); t(180, 197, '+', {size:22, b:true}); arrow([96, 140], [96, 160]); arrow([264, 140], [264, 160]);
t(180, 240, '= 7 and 1, as with the whole table', {size:14, c:'pos'});
```
Each GPU multiplies its own columns. Adding the two results gives exactly the answer of the uncut table.
:::

## Cut the tables, not the layers

You could put blocks 1 to 18 on one GPU and the rest on another. That works, and is called [pipeline parallelism](@big-many-servers), but for one token only one GPU works at a time while the other waits.

**Tensor parallelism** cuts inside each block instead. Attention is easy: with 4 heads and 2 GPUs, each gets 2 heads. The [feed-forward layer](@feed-forward) is cut through its middle. Now all GPUs work on the same token at the same moment, and each reads only its own part of the weights.

There is a price. At the end of each of the two parts of a block, the GPUs must **add their results** before they can go on. Then all of them hold the same `x` again.

Minnow makes this easy to try, because a half of Minnow is itself a small Minnow with 2 heads and a middle of 88:

```python run type hl=22-23
import torch
from minnow import Minnow, load, tokenizer

whole, tok = load(), tokenizer()

def half(k):                                 # the part for GPU k
    m = Minnow(num_attention_heads=2, num_key_value_heads=1,
               intermediate_size=88)
    new = {}
    for name, w in whole.state_dict().items():
        if any(p in name for p in ("q_proj", "k_", "v_proj", "gate", "up_")):
            w = w.chunk(2, 0)[k]             # half of the rows
        if any(p in name for p in ("o_proj", "down_proj")):
            w = w.chunk(2, 1)[k]             # half of the columns
        new[name] = w
    m.load_state_dict(new)
    return m.model

def step(gpus, ids):
    x = gpus[0].embed_tokens(torch.tensor([ids]))
    for blocks in zip(*[g.layers for g in gpus]):
        x = x + sum(b.self_attn(b.input_layernorm(x)) for b in blocks)
        x = x + sum(b.mlp(b.post_attention_layernorm(x)) for b in blocks)
    return gpus[0].norm(x) @ gpus[0].embed_tokens.weight.T

gpus, ids = [half(0), half(1)], tok.encode("One morning, Asha").ids
with torch.no_grad():
    apart = (step(gpus, ids) - whole(torch.tensor([ids]))).abs().max()
    print(f"largest difference: {apart:.6f}")
    for _ in range(12):
        ids.append(int(step(gpus, ids)[0, -1].argmax()))
print(tok.decode(ids))
cut = sum(p.numel() for p in gpus[0].layers.parameters())
print(f"blocks: {cut:,} of {217664 - 32768 - 64:,} numbers on each GPU")
```

Every `sum(...)` is one meeting of the GPUs. Here it is a plus sign. In a real server it is a message to all others, called an **all-reduce**.

Large servers also cut the table of tokens. The lesson leaves it whole to stay short.

## How many cards?

The sum is the one of [will it fit](@will-it-fit), over all cards. Some large models of today, with the sizes from their pages (read on 31 December 2026; for Sarvam, 105 billion x 2 bytes):

```python run
models = {"Sarvam 105B, 16 bits": 210, "GLM-5.4, as published": 780,
          "Kimi K3.1-Pro, 4 bits": 1560}       # GB of weights
cards = {"H100": 80, "H200": 141, "B300": 270}

for name, gb in models.items():
    line = []
    for card, size in cards.items():
        n = next((n for n in (1, 2, 4, 8) if n * size * 0.8 > gb), None)
        line.append(f"{n} x {card}" if n else f"more than 8 x {card}")
    print(f"{name:22}", ", ".join(line))
```

The 0.8 keeps a fifth of the memory for caches and the engine, a rule of thumb. The number of cards is 2, 4 or 8, because the heads must divide evenly. A server with eight GPUs has very fast links inside, so eight is the usual end of this method.

::: steps One block, two GPUs
```fig h=190 alt="Both GPUs hold the same x."
box(20, 40, 140, 110, '', {}); box(200, 40, 140, 110, '', {}); t(90, 28, 'GPU 1', {size:14}); t(270, 28, 'GPU 2', {size:14}); vec(42, 84, [1, -2, .5, 1.5], {cell:24, max:2.5}); vec(222, 84, [1, -2, .5, 1.5], {cell:24, max:2.5}); t(180, 176, 'the same x on both', {c:'soft', size:14});
```
Both start with the same list of numbers for each token.
```fig h=190 alt="Each GPU works with its own half of the tables and gets a different partial result."
box(20, 40, 140, 110, '', {}); box(200, 40, 140, 110, '', {}); t(90, 28, 'GPU 1', {size:14}); t(270, 28, 'GPU 2', {size:14}); t(90, 66, 'heads 1 and 2', {size:14}); t(270, 66, 'heads 3 and 4', {size:14}); vec(42, 84, [.5, -.5, 2, .2], {cell:24, max:2.5}); vec(222, 84, [-1, 1.5, .3, 2], {cell:24, max:2.5}); t(180, 176, 'nobody waits, nobody talks', {c:'soft', size:14});
```
Each works with its own half. The results are different, and neither is right alone.
```fig h=190 alt="The two results are sent across and added, so both hold the same sum."
box(20, 40, 140, 110, '', {}); box(200, 40, 140, 110, '', {}); t(90, 28, 'GPU 1', {size:14}); t(270, 28, 'GPU 2', {size:14}); vec(42, 84, [-.5, 1, 2.3, 2.2], {cell:24, max:2.5}); vec(222, 84, [-.5, 1, 2.3, 2.2], {cell:24, max:2.5}); arrow([162, 88], [198, 88], {c:'hot', sw:2.5}); arrow([198, 106], [162, 106], {c:'hot', sw:2.5}); t(180, 176, 'send, add, go on', {c:'hot', size:14});
```
They exchange and add. This happens twice in each block, for every token.
:::

## The command

One switch does all of it:

```sh plain gpu
$ vllm serve sarvamai/sarvam-105b --tensor-parallel-size 4 \
    --dtype bfloat16 --max-model-len 32768 --host 127.0.0.1
```

The files of this model are stored with 32 bits, 424 GB, twice what the GPUs need. `--dtype bfloat16` halves them while loading. Plan the disk and the download for the 424.

Four H100 cost 4 x ₹379.05 = ₹1,516 an hour at [E2E Networks](https://www.e2enetworks.com/pricing.md), plus 18% tax, or 4 x $4.39 = $17.56 at [Runpod](https://www.runpod.io/pricing) (both read on 31 December 2026). A month without a pause is about 730 hours, so switch it off when you only test.

::: predict Reading a prompt of 8,192 tokens, the GPUs exchange numbers in every block. How long does that take over a slow link?
```python run
blocks, width, tokens = 36, 4096, 8192           # Qwen3-8B
sent = blocks * 2 * width * 2 * tokens / 1e9     # two meetings, 16 bits
print(f"{sent:.1f} GB to exchange for one prompt")
for name, speed in {"NVLink 4": 450, "PCIe 4": 32}.items():
    print(f"{name:9} {sent / speed * 1000:4.0f} ms")   # one direction
```
---
With NVLink it hardly shows, over PCIe it adds about 0.15 seconds to each long prompt. That is why the [links](@links) between the GPUs matter as much as the GPUs. For cards without NVLink, like the L40S, vLLM's docs advise pipeline parallelism instead.
:::

::: trap Two GPUs for a model that fits on one
If the model fits on one card, do not cut it. The GPUs would spend time on meetings for nothing. Run **two whole copies** and share the users between them (`--data-parallel-size 2`). Cutting is for models that do not fit, or when one single user must get faster answers.
:::

::: exercise Three cards
You found a cheap machine with 3 GPUs of 80 GB. Qwen3-8B has 32 heads. Can you use `--tensor-parallel-size 3`? What else could you do with a model that needs all three cards?
---
```python run
for gpus in (2, 3, 4, 8):
    note = "" if 32 % gpus == 0 else "  does not work"
    print(f"{gpus} GPUs: {32 / gpus:.1f} heads each{note}")
```
A head cannot be cut in three. vLLM's docs give the way out: `--tensor-parallel-size 1 --pipeline-parallel-size 3`, which cuts between blocks. It handles uneven numbers.
:::

::: quiz With tensor parallelism on 4 GPUs, what does each GPU hold?
- [ ] A quarter of the blocks, complete
- [ ] The whole model, and a quarter of the users
- [x] A quarter of nearly every table, in all blocks
---
The first is pipeline parallelism, the second is data parallelism. In tensor parallelism all four work on every token together, and add their parts twice in each block.
:::

::: recap
- Too large for one card: cut every table, and add the partial results.
- The answer is the same, apart from tiny rounding differences.
- The GPUs meet twice in each block, so they need fast links and the same server.
- `--tensor-parallel-size` = number of GPUs, which must divide the heads.
- If it fits on one card, use copies instead of cuts.
:::
