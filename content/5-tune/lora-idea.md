---
title: Two thin tables beside a big one
lead: "LoRA leaves the model as it is and trains a small addition. You work out by hand why a few thousand numbers can steer a table of millions."
docs: LoRA: Low-Rank Adaptation of Large Language Models | https://arxiv.org/abs/2106.09685; LoRA settings (PEFT 0.22) | https://raw.githubusercontent.com/huggingface/peft/v0.22.0/docs/source/package_reference/lora.md; LoRA Without Regret | https://thinkingmachines.ai/blog/lora/
---
::: strip
```fig h=270 alt="A standing column of 3 numbers times a lying row of 4 numbers fills a table of 12 numbers."
const b = [2, -1, 1], a = [1, 0, -2, 3];
t(60, 28, 'B', {b:true, c:'hot'}); grid(40, 92, b.map(v => [v]), {cell:42, show:0, size:15, max:6});
t(262, 28, 'A', {b:true, c:'hot'}); grid(130, 40, [a], {cw:42, ch:36, show:0, size:15, max:6});
grid(130, 92, b.map(v => a.map(q => v * q || 0)), {cell:42, show:0, size:15, max:6});
t(214, 240, '7 numbers make 12', {b:true}); t(320, 160, 'B x A', {size:14, c:'soft', a:'start'});
```
Each cell is the number at its left times the number above it. Three and four numbers fill a table of twelve.

```fig h=270 alt="To scale: a square table of 4096 by 4096 with a line below and a line at the right side, as thin as a hair."
box(40, 34, 190, 190, '16,777,216', {fill:'neg', b:true, sub:'frozen weights'}); path('M235.6 34h.8v190h-.8Z', {fill:'hot'}); path('M40 229.6h190v.8h-190Z', {fill:'hot'});
arrow([276, 92], [240, 92], {c:'hot'}); t(282, 78, 'B: 4,096\nby 16', {a:'start', size:14, c:'hot'}); t(135, 256, 'A: 16 by 4,096', {size:14, c:'hot'}); t(135, 22, 'one table of a large model', {size:14});
```
A 4,096 by 4,096 table with a LoRA of rank 16, drawn to scale. The two yellow hairlines are all that is trained.
:::

## A small addition, not a new model

[Full training](@full-tuning) changes every number of a table W. Call the change D. After training you have W + D, and D is as large as W.

LoRA (low-rank adaptation) says: keep W **frozen**, and build D from two thin tables, **B times A**. Only A and B learn.

- The table W has `out` rows and `in` columns.
- A has `r` rows and `in` columns. B has `out` rows and `r` columns.
- So you train `r x (in + out)` numbers in place of `in x out`.

The small number `r` is the **rank**. It says how many independent patterns the change may contain. In the picture r is 1: every row is the same row (1, 0, -2, 3), only multiplied by 2, by -1 or by 1. With r = 2 you may add a second such pattern, and so on.

::: hand Count for Minnow
Put a LoRA of rank 4 on `q_proj` (64 by 64) and `v_proj` (64 in, 32 out) in all 4 blocks. How many numbers learn? How many does full training move?
---
`q_proj`: 4 x (64 + 64) = 512. `v_proj`: 4 x (64 + 32) = 384. Together 896 in a block, and 4 blocks give **3,584**. Full training moves all 217,664. That is 1.6% of the weights.
:::

## Three details that make it work

1. **It begins as nothing.** A starts with random numbers, B with zeros. B times A is then zero, so before the first step the model is exactly the old one.
2. **A volume knob.** The addition is multiplied by `alpha / r`. With alpha = 8 and r = 4 that is 2.
3. **It can disappear into the model.** B times A has the same shape as W. After training you can add it to W once, and the model has its old size and its old speed. Or you keep it apart, as a small file that you can swap: see [One base, many adapters](@serve-adapters).

```python run
import torch
from minnow import load

W = load().model.layers[1].mlp.up_proj.weight.data
r, alpha = 4, 8
torch.manual_seed(0)
A, B = torch.randn(r, 64), torch.randn(176, r)      # B would start as zeros

change = B @ A * (alpha / r)
print("W:", tuple(W.shape), " change:", tuple(change.shape))
print("numbers in W:", W.numel(), " in A and B:", A.numel() + B.numel())
print("rank of the change:", torch.linalg.matrix_rank(change).item())

x = torch.randn(64)
beside = W @ x + B @ (A @ x) * (alpha / r)
merged = (W + change) @ x
print("same result:", torch.allclose(beside, merged, atol=1e-3))
```

The order in `B @ (A @ x)` matters for speed: 64 numbers go down to 4 and up again to 176. The big change table is never built while training.

## Is so little enough?

The LoRA paper trained GPT-3, with 175 billion weights, with 10,000 times fewer trainable numbers and a third of the GPU memory. Quality was equal to or better than full training. The usual explanation is that a trained model needs only a simple push in a few directions to do a new job.

Is that true for Minnow? You have the real change D: `minnow-chat` minus the base.

::: predict How much of the change of full training lies in its 4 strongest patterns?
```python run
import torch
from minnow import load

base, chat = load().state_dict(), load("minnow-chat").state_dict()
print("patterns kept        1       4      16     all")
for name in ("self_attn.q_proj", "self_attn.v_proj", "mlp.up_proj"):
    key = f"model.layers.1.{name}.weight"
    D = chat[key] - base[key]
    s = torch.linalg.svdvals(D) ** 2        # strength of each pattern
    part = "".join(f"{s[:r].sum() / s.sum():8.0%}" for r in (1, 4, 16, 64))
    print(f"{name:17}{part}")
```
---
Between 21% and 37%. The change that full training made is **not** thin: it is spread over many patterns.

That does not kill the idea. Nothing keeps full training thin, and much of its movement may not be needed for the job. The right question is whether **some** thin change does the job. In the [next lesson](@lora-run) you train one, and it does.
:::

::: trap "Low rank means low quality"
A report called LoRA Without Regret (Thinking Machines, 2025) compared both ways carefully. On small and middle-sized data sets LoRA reached the same quality as full training, if it sat on **all** layers. It fell behind when there was more to learn than the thin tables can hold. So for a few thousand examples start with LoRA. For a new language with millions of pages, train all weights.
:::

::: exercise Count for a large model
In Qwen3-8B, `up_proj` takes 4,096 numbers in and gives 12,288 out. Compute the size of W and of a LoRA with rank 16.
---
```python run
wide, tall, r = 4096, 12288, 16
print(f"W:    {wide * tall:,}")
print(f"LoRA: {r * (wide + tall):,}")
print(f"{wide * tall / (r * (wide + tall)):.0f} times fewer")
```
The larger the table, the better the bargain: W grows with the product of its sides, a LoRA only with their sum.
:::

::: quiz Right after a LoRA is added, before any training, what does the model answer?
- [ ] Nonsense, because A is random
- [x] Exactly what it answered before
- [ ] Nothing, because B is zero
---
B is zero, so B times A is zero, whatever A holds. Zero is added to every table. The model is unchanged until the first step moves B.
:::

::: recap
- LoRA freezes W and trains B and A, so that W + B x A does the new job.
- It trains r x (in + out) numbers in place of in x out.
- It starts as no change at all, and it can be merged into W at the end.
:::
