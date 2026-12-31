---
title: Same sums, faster code
lead: "Two lines of PyTorch can make attention several times faster without changing one digit that matters. You will measure one of them."
docs: FlashAttention | https://arxiv.org/abs/2205.14135; scaled_dot_product_attention | https://raw.githubusercontent.com/pytorch/pytorch/v2.16.0/torch/nn/functional.py; torch.compile | https://raw.githubusercontent.com/pytorch/pytorch/v2.16.0/torch/__init__.py
---
::: strip
```fig h=250 alt="The plain way writes a full table of scores to slow memory and reads it back several times."
t(180, 26, 'plain: the table travels', {b:true}); const S = range(9, i => range(9, j => j > i ? null : .25 + .75 * Math.abs(Math.sin(i * 1.3 + j))));
grid(20, 54, S, {cell:15}); t(88, 212, 'all scores', {c:'soft', size:13.5}); box(262, 82, 80, 80, 'cores', {c:'pos'});
[['score', 88], ['mask', 108], ['softmax', 128], ['mix', 148]].forEach(([l, y], i) => { arrow(i % 2 ? [258, y] : [164, y], i % 2 ? [164, y] : [258, y], {c:'neg'}); t(211, y - 5, l, {size:13, c:'soft'}); }); t(180, 238, 'four trips through slow memory', {size:14});
```
Step by step, the full table of scores is written to memory and read again.

```fig h=250 alt="FlashAttention works tile by tile: one tile is calculated, used and forgotten beside the cores."
t(180, 26, 'in tiles: the table stays', {b:true}); range(3, r => range(3, c => { if (c <= r) { const on = r === 1 && c === 1; if (on) range(9, k => heat(.4 + .06 * k, 1, 20 + c * 45 + (k % 3) * 15, 54 + r * 45 + Math.floor(k / 3) * 15, 15, 15)); else box(21 + c * 45, 55 + r * 45, 43, 43, '', {fill:'n', c:'line'}); } }));
t(88, 212, 'one tile at a time', {c:'soft', size:13.5}); box(230, 70, 112, 104, 'cores', {c:'pos', sub:'score, mask,\nsoftmax, mix'}); arrow([112, 121], [226, 121], {c:'hot'}); t(180, 238, 'only the result goes to memory', {size:14});
```
FlashAttention finishes one small tile beside the cores and forgets it. The numbers are the same.
:::

## The table nobody needs

[Attention](@queries-keys) compares every token with every earlier one. For a text of 32,768 tokens, one head makes a table with a billion scores. In 16 bits that is 2.1 GB, for **one** head of one layer. The table is only a step on the way: after the weighted sum nobody looks at it again.

The program for such a sum on a GPU is called a **kernel**. A simple program starts one kernel for the scores, one for the mask, one for the softmax and one for the mix, and each of them sends the whole table to the GPU's memory and back. Again, [memory is the slow part](@speed-limit).

FlashAttention does all four things for a small tile of the table, while the tile is still beside the cores. Only the finished result leaves. This is not an approximation: the paper stresses that the attention is exact. It is also a lesson about speed in general. The number of sums did not go down. The number of trips did.

In PyTorch you ask for it with one function. It chooses the best kernel for your machine by itself.

```python run vary hl=13-14
import time, torch
import torch.nn.functional as F

torch.manual_seed(0); torch.set_num_threads(1)
T = 1024                                       # tokens
q, k, v = [torch.randn(1, 8, T, 64) for _ in range(3)]

def plain():
    score = q @ k.transpose(-2, -1) / 64 ** 0.5
    future = torch.ones(T, T, dtype=torch.bool).triu(1)
    return score.masked_fill(future, float("-inf")).softmax(-1) @ v

def fast():
    return F.scaled_dot_product_attention(q, k, v, is_causal=True)

for job in (plain, fast):
    best = 9
    for _ in range(7):
        t0 = time.perf_counter(); job()
        best = min(best, time.perf_counter() - t0)
    print(f"{job.__name__:5} {best * 1000:4.0f} ms")
print(f"largest difference {(plain() - fast()).abs().max().item():.7f}")
```

This was one core of an ordinary processor, with PyTorch's tiled version for processors. On an NVIDIA GPU the same line can pick a FlashAttention kernel, if the numbers have 16 bits. With 32 bits it takes another fast one. The numbers differ only in the seventh digit, because the sums are added in another order.

## Join the small steps

The rest of a [block](@whole-model) has the same illness in a milder form. A norm alone is four small steps: square, mean, root, multiply. Then come activations and additions. Each is a kernel of its own, with its own trip to memory, and Python starts every one of them. `torch.compile` looks at your model, joins neighbouring steps into one kernel (**fusing**) and takes Python out of the way.

```python plain gpu
model = torch.compile(model)                          # a good first try
model = torch.compile(model, mode="reduce-overhead")  # for small batches
torch.set_float32_matmul_precision("high")            # allow faster 32-bit sums
```

The first call is slow, because the new code has to be built. Later calls get the gain. If the shape of your input changes all the time, it may be built again and again, so give it inputs of a few fixed sizes.

```fig w=720 h=170 alt="Above, five separate steps, each with a trip to memory. Below, the four small steps are joined to one kernel, and two trips are left." cap="Fusing the norm before attention: the same sums with fewer trips. Each mark below a box is one trip to memory. The large multiplication with a table of weights stays a kernel of its own."
const L = ['square', 'mean', 'root', 'multiply', 'q_proj']; L.forEach((s, i) => { box(120 + i * 118, 18, 96, 38, s, {c:'pos', mono:i === 4}); line(168 + i * 118, 60, 168 + i * 118, 76, {c:'neg', sw:5}); }); t(104, 42, 'separate', {a:'end'});
box(120, 96, 450, 38, 'square + mean + root + multiply', {c:'pos'}); box(592, 96, 96, 38, 'q_proj', {c:'pos', mono:true}); line(345, 138, 345, 154, {c:'neg', sw:5}); line(640, 138, 640, 154, {c:'neg', sw:5}); t(104, 120, 'fused', {a:'end'});
```

::: note You already get this
vLLM, SGLang, TensorRT-LLM and llama.cpp bring their own fast kernels. You need the lines above when you write or train a model **yourself** in PyTorch. When you serve a known model, choosing a good server does the same job. The PyTorch names were checked in version 2.16 on 31 December 2026.
:::

::: trap Measuring the wrong thing
On a GPU, Python hands over the work and runs on without waiting. A clock around `model(x)` then shows a wonderful 0.2 ms, and only the handing over was measured. Call `torch.cuda.synchronize()` before you read the clock, and leave out the first calls, which include the building.
:::

::: exercise Put it into Minnow
Write a new `forward` for Minnow's attention with `scaled_dot_product_attention`, without a cache. Check that the scores of the whole model stay the same.
---
```python run hl=10-12
import torch
import torch.nn.functional as F
from minnow import Attention, load, rotate, tokenizer

def quick(self, x, cache=None, keep=None):
    B, T, _ = x.shape
    q, k, v = [p(x).view(B, T, -1, self.c.head_dim).transpose(1, 2)
               for p in (self.q_proj, self.k_proj, self.v_proj)]
    q, k = rotate(q), rotate(k)
    k, v = k.repeat_interleave(2, 1), v.repeat_interleave(2, 1)
    out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    return self.o_proj(out.transpose(1, 2).reshape(B, T, -1))

ids = torch.tensor([tokenizer().encode("One morning, Asha went to").ids])
with torch.no_grad():
    old = load()(ids)
    Attention.forward = quick
    new = load()(ids)
print(f"largest difference {(old - new).abs().max().item():.6f}")
```
Mask, division and softmax are gone from your code. They happen inside the one call.
:::

::: quiz Why is FlashAttention faster?
- [ ] It leaves out scores that are nearly zero
- [ ] It rounds the scores to fewer bits
- [x] It keeps the scores beside the cores and never sends the full table to memory
---
Same scores, same result. What it saves is traffic.
:::

::: recap
- The table of attention scores is huge and only needed for a moment.
- `scaled_dot_product_attention` calculates it in tiles, with the same result.
- `torch.compile` joins small steps, so fewer trips to memory remain.
- A server like vLLM already does both.
:::
