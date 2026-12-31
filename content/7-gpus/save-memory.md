---
title: Make training fit in memory
lead: "Your GPU says it is out of memory. There are eight ways to use less, and each one has a price. Start with the ones that are nearly free."
docs: PyTorch performance tuning guide | https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html; QLoRA | https://arxiv.org/abs/2305.14314
---
::: strip
```fig w=720 h=290 alt="Memory to train an 8B model: 128 GB in FP32, 64 GB in BF16, about 16 GB with LoRA, about 5 GB with QLoRA." cap="Memory for training a model of 8 billion weights, before the activations. True to scale. In practice the library leaves the token tables in 16 bits, so QLoRA for Qwen3-8B holds about 6 to 7 GB."
const S = 540, X = 150, L = [['all, FP32', [['weights', 32, 'neg'], ['gradients', 32, 'pos'], ['AdamW, 2 numbers each', 64, 'sand']], '128 GB'], ['all, BF16', [['weights', 16, 'neg'], ['grad.', 16, 'pos'], ['AdamW', 32, 'sand']], '64 GB'], ['LoRA', [['weights', 16, 'neg'], ['', .3, 'pos']], 'about 16 GB'], ['QLoRA', [['', 4.5, 'neg'], ['', .3, 'pos']], 'about 5 GB']];
L.forEach(([n, p, s], i) => { const y = 24 + i * 64; t(X - 14, y + 27, n, {a:'end', b:true}); const W = p.reduce((a, q) => a + q[1], 0) / 128 * (S - 80); stack(X, y, W, 42, p); t(X + W + 10, y + 27, s, {a:'start', mono:true, size:14, c:'soft'}); });
```
The weights are only a quarter of the bill. When you train all of them, gradients and the optimiser cost three times as much again.
:::

## Where the memory goes

Four things must be in memory during training. The **weights**. One **gradient** for each weight that learns. Two more numbers for each of those in the [AdamW optimiser](@optimiser). And the **activations**: the results of each layer, which are kept because the way [backwards](@backprop) needs them.

The first three grow with the number of weights that learn. The activations grow with the batch and with the length of the text. So first find out which of the two is too large. If the program stops while loading or at the first `optimizer.step()`, it is the weights. If it stops when a long text comes, it is the activations.

| Way | What it saves | What it costs |
|---|---|---|
| 1. Smaller batch, with accumulation | Activations, in proportion | A little speed |
| 2. BF16 in place of FP32 | Half of everything that you store in BF16 | Almost nothing on a modern GPU |
| 3. Activation checkpointing | Most of the activations | Each block is calculated twice: about a third more time |
| 4. Shorter texts | Activations, in proportion | Long examples are cut |
| 5. [LoRA](@lora-idea) | Nearly all gradients and optimiser numbers | Can learn less from very large data sets |
| 6. [QLoRA](@qlora) | About three quarters of the weights too | Slower steps, a little rounding |
| 7. [Sharding](@many-gpu-training) over several GPUs | Each GPU holds one part | More GPUs, and traffic between them |
| 8. Offload to the computer's memory | Whatever you move out | Very slow: everything travels over PCIe |

The amounts are rules of thumb. Ways 1 to 4 keep the training method the same. Try them first. One detail about way 2: with `torch.autocast` the weights stay in FP32 and only the activations shrink. If you load the model itself in BF16, all of it shrinks.

## Way 1: many small batches, one step

You want 16 texts in a batch and only 4 fit. Calculate the gradients for 4, keep them, add those of the next 4, and move the weights only after all 16. This is **gradient accumulation**. PyTorch does the adding by itself, because `backward()` adds to the gradients that are already there.

```python run hl=16-17
import torch
import torch.nn.functional as F
from minnow import load

torch.manual_seed(0)
m, ids = load(), torch.randint(3, 512, (16, 49))
x, y = ids[:, :-1], ids[:, 1:]
loss = lambda a, b: F.cross_entropy(m(a).flatten(0, 1), b.flatten())
grads = lambda: torch.cat([p.grad.flatten() for p in m.parameters()])

loss(x, y).backward()
big = grads().clone()

m.zero_grad()
for i in range(0, 16, 4):
    part = loss(x[i:i + 4], y[i:i + 4]) / 4      # 4 parts, so divide by 4
    part.backward()
small = grads()
print(f"largest gradient   {big.abs().max():.4f}")
print(f"largest difference {(big - small).abs().max():.7f}")
```

The two gradients are the same, apart from rounding. The memory for activations is a quarter.

::: trap Dividing by the number of parts, when the parts are not equal
`/ 4` is right only if each part has the same number of tokens that count. In fine-tuning they differ, because questions are [masked](@data-format) and answers have different lengths. Then add up the loss of all tokens (`reduction="sum"`) and divide by the number of tokens in the **whole** batch. Good training libraries do this for you. Your own loop does not.
:::

## Way 3: forget, then calculate again

**Activation checkpointing** keeps only what enters each block. On the way back, it runs the block again to get the inner results.

::: steps Backwards through four blocks, with little memory
```fig h=190 alt="Forward: four blocks run and only the input of each block is stored."
t(180, 24, 'forward: store only what goes in', {b:true});
for (let i = 0; i < 4; i++) { box(24 + i * 82, 64, 66, 44, 'block ' + (i + 1), {size:14}); dot(16 + i * 82, 86, 6, 'neg'); }
t(180, 150, '4 stored tables', {c:'neg'});
```
The inner results of each block are thrown away at once.

```fig h=190 alt="Backward at block 4: it is run again from its stored input, its inner results are used and dropped."
t(180, 24, 'backward, block 4', {b:true});
for (let i = 0; i < 4; i++) { box(24 + i * 82, 64, 66, 44, 'block ' + (i + 1), {size:14, fill: i === 3 ? 'pos' : 'card'}); dot(16 + i * 82, 86, 6, 'neg'); }
t(180, 150, 'run it again, use the results, drop them', {c:'pos', size:14});
```
Block 4 is run a second time from its stored input. Now its inner results exist, for a moment.

```fig h=190 alt="Backward at block 3: the same again, block 4 is finished."
t(180, 24, 'backward, block 3', {b:true});
for (let i = 0; i < 4; i++) { box(24 + i * 82, 64, 66, 44, i === 3 ? 'done' : 'block ' + (i + 1), {size:14, fill: i === 2 ? 'pos' : 'card'}); if (i < 3) dot(16 + i * 82, 86, 6, 'neg'); }
t(180, 150, 'only one block is in memory in full', {c:'pos', size:14});
```
The same for block 3. At no time are the inner results of two blocks needed together.
:::

PyTorch can tell us each table that it keeps for the way back. Count the bytes with and without checkpointing.

```python run hl=17
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from minnow import load

m, ids = load(), torch.randint(3, 512, (16, 101))
for save in (False, True):
    kept, runs = {}, []
    hook = m.model.layers[0].register_forward_pre_hook(lambda *a: runs.append(1))
    def note(t):                              # called for each kept table
        s = t.untyped_storage()
        kept[s.data_ptr()] = s.nbytes()
        return t
    with torch.autograd.graph.saved_tensors_hooks(note, lambda t: t):
        x = m.model.embed_tokens(ids[:, :-1])
        for block in m.model.layers:
            x = checkpoint(block, x, use_reentrant=False) if save else block(x)
        scores = m.model.norm(x) @ m.model.embed_tokens.weight.T
        loss = F.cross_entropy(scores.flatten(0, 1), ids[:, 1:].flatten())
    m.zero_grad(); loss.backward(); hook.remove()
    print(f"checkpointing {save!s:5}  kept {sum(kept.values()) / 1e6:4.1f} MB, "
          f"block 1 ran {len(runs)} time(s)")
```

In a library you only switch it on. In Hugging Face's trainer the option is `activation_checkpointing=True`. Older guides write `gradient_checkpointing`, which is the former name of the same thing.

## Way 8, and why it is the last

Offloading keeps a part of the weights in the ordinary memory of the computer and copies it to the GPU when needed. The copy goes over [PCIe](@links). By hand: PCIe 5.0 moves about 64 GB/s in one direction. The weights of an 8B model in BF16 are 16 GB, so one trip takes a quarter of a second. An H100 reads the same 16 GB from its own memory in about 5 thousandths of a second. Offloading is a way to make something run at all, not a way to run it well.

::: exercise Add up a plan
You have one GPU with 24 GB and a model of 8 billion weights. Write the sum for full training in BF16, for LoRA, and for QLoRA with 4.5 bits for each weight. The adapter has 20 million weights in FP32. Leave activations out.
---
```python run
def need(base_bits, base=8e9, learn=20e6, learn_bytes=4):
    weights = base * base_bits / 8
    return (weights + learn * learn_bytes * 4) / 1e9   # weight, gradient, 2 x AdamW

print(f"all in BF16  {8e9 * 2 * 4 / 1e9:5.1f} GB")
print(f"LoRA, BF16   {need(16):5.1f} GB")
print(f"QLoRA        {need(4.5):5.1f} GB")
```
Full training does not fit. LoRA leaves about 7 GB for activations, which is enough for a small batch with checkpointing. QLoRA leaves most of the card free.
:::

::: quiz Training runs well for an hour, then stops with "out of memory" on one long text. What helps, without changing the method?
- [ ] A smaller learning rate
- [x] A smaller batch with accumulation, or activation checkpointing
- [ ] More loader workers
---
Long texts make the activations larger. Weights and optimiser did not change during the hour. The [tuning guide](https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html) of PyTorch gives one more tip: run the longest batch first, so that a crash comes in the first minute.
:::

::: recap
- Full training needs about four times the memory of the weights, plus activations.
- Accumulation gives the same gradients as a large batch, if you count tokens correctly.
- Checkpointing trades time for memory: it keeps the inputs of blocks and calculates the rest again.
- LoRA removes gradients and optimiser numbers. QLoRA also shrinks the weights.
:::
