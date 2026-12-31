---
title: FP32, BF16, FP8 and what they lose
lead: "Every weight is stored with a fixed number of bits. Fewer bits mean less memory and faster sums, and gaps between the numbers that you can hit exactly."
docs: Mixed Precision Training | https://arxiv.org/abs/1710.03740; Automatic mixed precision, PyTorch 2.16 | https://docs.pytorch.org/docs/2.16/amp.html
---
::: strip
```fig h=280 alt="The bits of five formats: one for the sign, some for the size and the rest for the detail."
const F = [['FP32', 8, 23], ['FP16', 5, 10], ['BF16', 8, 7], ['FP8', 4, 3], ['FP4', 2, 1]], u = 8.6; t(180, 24, 'where the bits go', {b:true});
F.forEach(([n, e, m], i) => { const y = 42 + i * 38; t(56, y + 17, n, {a:'end', b:true, size:14.5}); for (let j = 0; j < 1 + e + m; j++) path(`M${66 + j * u} ${y}h${u - 1.4}v23h${-u + 1.4}Z`, {fill: j ? j <= e ? 'pos' : 'neg' : 'soft'}); });
t(66, 250, 'size', {a:'start', c:'pos', size:14.5}); t(112, 250, 'how large or small it may be', {a:'start', c:'soft', size:14}); t(66, 271, 'detail', {a:'start', c:'neg', size:14.5}); t(112, 271, 'how fine the steps are', {a:'start', c:'soft', size:14});
```
One bit for the sign, a group for the size, the rest for detail. BF16 keeps the range of FP32 and gives up detail.

```fig h=280 alt="All positive values of FP4 up to 6 and of FP8 up to 6 on a line: FP4 has eight, FP8 has many, denser near zero."
t(180, 24, 'every value from 0 to 6', {b:true}); const X = v => 24 + v * 52, q = [0, .5, 1, 1.5, 2, 3, 4, 6], e = [0]; for (let i = -6; i <= 2; i++) for (let k = 0; k < 8; k++) { const v = 2 ** i * (1 + k / 8); if (v <= 6) e.push(v); }
t(24, 66, 'FP8', {a:'start', b:true}); line(24, 100, 336, 100, {c:'line'}); e.forEach(v => line(X(v), 82, X(v), 100, {c:'neg', sw:1.6}));
t(24, 152, 'FP4', {a:'start', b:true}); line(24, 190, 336, 190, {c:'line'}); q.forEach(v => { line(X(v), 168, X(v), 190, {c:'pos', sw:3}); t(X(v), 208, String(v), {size:13, mono:true, c:'soft'}); });
t(180, 250, 'steps are fine near 0, coarse far away', {size:14.5, c:'soft'});
```
FP4 has eight values from zero up, and the same ones below zero. A number between them must move to one of them.
:::

## Floating point in one minute

Scientists write 0.00042 as 4.2 · 10⁻⁴: a size and some digits. A computer does the same with powers of two. The **size** bits say between which two powers of two the number lies. The **detail** bits cut that stretch into equal steps.

So the gaps are small near zero and grow with the number. That suits a model, because most of its weights are close to zero.

```python run
import torch

print("format         largest    after 1 comes   1/3 becomes  8B weights")
for name, bits in [("float32", 32), ("float16", 16), ("bfloat16", 16),
                   ("float8_e4m3fn", 8)]:
    f = getattr(torch, name)
    info = torch.finfo(f)
    third = torch.tensor(1 / 3).to(f).to(torch.float32).item()
    print(f"{name:14}{info.max:8.3g}    {1 + info.eps:.8f}   {third:.8f}"
          f"   {8 * bits / 8:4.0f} GB")
```

FP16 and BF16 have the same 16 bits and spend them differently. FP16 is finer, and its largest number is 65,504. During training, sums can pass that and become infinite. BF16 almost never overflows. That is the main reason why it became the usual format for training and for published weights. FP8 comes in two versions. The table shows the one with more detail, called E4M3.

## Why training mixes them

Use BF16 for everything and many small steps get lost. One small sum shows why.

::: predict A weight is 0.5. In each of 1,000 steps we add 0.0001. What is it at the end, in FP32 and in BF16?
```python run
import torch

for f in (torch.float32, torch.bfloat16):
    w = torch.tensor(0.5, dtype=f)
    for _ in range(1000):
        w = w + torch.tensor(0.0001, dtype=f)
    print(f"{str(f):15} {w.item():.4f}")
```
---
In BF16 it did not move at all. The next number after 0.5 is 0.5039. An addition of 0.0001 is rounded away, every single time. A thousand small lessons, and nothing was learned.
:::

The answer is **mixed precision**. The heavy work, the products of large tables, runs in BF16. The true copy of the weights stays in FP32, and the small steps are added there. The Llama 3 paper describes this: [computing in BF16, collecting the slopes in FP32](https://arxiv.org/pdf/2407.21783).

```fig w=720 h=206 alt="Mixed precision: weights in FP32 are copied to BF16, used for the large products, and the small steps are added to the FP32 copy."
const a = box(20, 62, 170, 70, 'true weights', {fill:'neg', sub:'FP32, 4 bytes'}), b = box(275, 62, 170, 70, 'large products', {fill:'pos', sub:'BF16, 2 bytes'}), c = box(530, 62, 170, 70, 'slopes', {fill:'hot', sub:'FP32, 4 bytes'});
arrow([192, 97], [273, 97], {label:'round'}); arrow([447, 97], [528, 97], {label:'collect'}); arrow([615, 134], [105, 134], {bend:-.075, c:'soft'}); t(360, 194, 'add the small step here, where it is not lost', {size:14.5, c:'soft'});
```

In PyTorch it is one line around the forward pass. It also runs on an ordinary processor:

```python run
import torch, torch.nn.functional as F
from corpus import stories
from minnow import load, tokenizer

tok, model = tokenizer(), load()
ids = [t for s in stories(40, seed=99) for t in tok.encode(s).ids + [0]]
rows = torch.tensor(ids[:16 * 97]).view(16, 97)

def loss():
    return F.cross_entropy(model(rows[:, :-1]).flatten(0, 1).float(),
                           rows[:, 1:].flatten())

plain = loss()
with torch.autocast("cpu", dtype=torch.bfloat16):
    mixed = loss()
mixed.backward()
print(f"FP32 {plain.item():.4f}   mixed {mixed.item():.4f}")
print("weights and slopes are kept in",
      model.model.layers[0].mlp.up_proj.weight.grad.dtype)
```

The loss is the same to about three digits. On a GPU the products are much faster in 16 bits: you will meet these speeds on every [data sheet](@read-spec).

## Down to 8 and 4 bits

Newer GPUs also train in FP8 and even FP4. Eight values cannot cover both 0.001 and 300, so a small block of numbers shares one scale: store the scale once with more bits, and the FP4 values only say how the numbers of this block compare. NVFP4 and MXFP4 are two such recipes. The same idea makes a finished model smaller, and you try it in [Fewer bits](@fewer-bits).

::: trap Reading "8-bit" as one thing
FP8 and INT8 both use 8 bits. INT8 has equal steps everywhere, FP8 has fine steps near zero. A GPU can be fast in one and slow in the other. And a model file in FP8 is not the same as one in INT8. Read the exact name before you compare or download.
:::

::: exercise Round the whole model
Convert all weights of Minnow to BF16 and back, then to FP8 (E4M3) and back. How much does the loss change each time?
---
```python run
import torch, torch.nn.functional as F
from corpus import stories
from minnow import load, tokenizer

tok = tokenizer()
ids = [t for s in stories(80, seed=99) for t in tok.encode(s).ids + [0]]
rows = torch.tensor(ids[:32 * 97]).view(32, 97)
for name in ["float32", "bfloat16", "float8_e4m3fn"]:
    model = load()
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(p.to(getattr(torch, name)).float())
        loss = F.cross_entropy(model(rows[:, :-1]).flatten(0, 1), rows[:, 1:].flatten())
    print(f"{name:14} loss {loss.item():.4f}")
```
BF16 costs nothing that you can measure here. FP8 costs a little, with a file a quarter of the size of FP32. Using a finished model needs less detail than training one.
:::

::: quiz Why does mixed-precision training keep a copy of the weights in FP32?
- [ ] Because the model is published in FP32
- [x] Because the steps are often smaller than the gap between two BF16 numbers
- [ ] Because GPUs cannot multiply in FP32
---
The products can live with 16 bits. The slow collecting of thousands of tiny steps cannot, because each would be rounded away.
:::

::: recap
- Size bits give the range, detail bits give the fineness.
- BF16 has the range of FP32 with 2 bytes. It is the usual format for training and for published weights.
- Train with products in BF16 and the true weights in FP32.
- FP8 and FP4 need care with scales. FP8 and INT8 are different things.
:::
