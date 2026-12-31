---
title: The same model in fewer bits
lead: "You will squeeze Minnow from 32 bits per weight to 8, 4, 3 and 2, and see exactly where it breaks."
docs: LLM.int8() | https://arxiv.org/abs/2208.07339; GPTQ | https://arxiv.org/abs/2210.17323; AWQ | https://arxiv.org/abs/2306.00978
---
::: strip
```fig h=250 alt="A ruler with seven marks. Four weights jump to the nearest mark."
t(180, 26, '3 bits: seven marks', {b:true}); const X = v => 180 + v * 158; line(X(-.95), 150, X(.95), 150, {c:'soft'});
range(7, i => { const v = (i - 3) * .3; line(X(v), 142, X(v), 158, {c:'neg', sw:3}); if (i % 3 === 0 || true) t(X(v), 180, v.toFixed(1).replace('-', '\u2212').replace('0.0', '0'), {size:13, mono:true, c:'soft'}); });
[[.9, .9], [-.3, -.3], [.12, 0], [-.72, -.6]].forEach(([a, b]) => { dot(X(a), 84, 5, 'pos'); arrow([X(a), 92], [X(b), 138], {c:'pos'}); t(X(a), 70, a.toFixed(2).replace('-', '\u2212'), {size:13, mono:true}); });
t(180, 222, 'every weight moves to the nearest mark', {c:'soft', size:14});
```
Quantising is rounding. With 3 bits there are only seven marks to choose from.

```fig h=250 alt="Loss of Minnow against bits per weight: flat from 8 to 4 bits, a little higher at 3, and a jump to 7.35 at 2 bits."
const b = R.bits.map(([x, l]) => [x, l]); plot(50, 44, 286, 144, [{p:b.slice().reverse(), c:'pos', dots:true}], {x0:2, x1:8, y0:0, y1:7.6, xt:[[2, '2'], [3, '3'], [4, '4'], [6, '6'], [8, '8']], yt:[[0, '0'], [2, '2'], [4, '4'], [6, '6']], xl:'bits for each weight', yl:'loss'});
t(108, 58, 'broken', {a:'start', c:'hot'}); t(230, 164, 'as good as 32 bits', {c:'neg', size:14});
```
Minnow doesn't notice 4 bits. At 2 bits it is worse than a model that was never trained.
:::

## Round to a few marks

A weight is stored in 16 or 32 [bits](@number-formats). Most of that precision is not needed: the model works with sums of thousands of products, and small errors, some up and some down, mostly cancel each other.

To **quantise** a row of weights, take the largest one, divide the range up to it into equal steps, and store for each weight only **the number of steps**. Beside the row you keep the size of one step, called the **scale**.

::: hand Four weights in 3 bits
Quantise 0.90, -0.30, 0.12 and -0.72. With 3 bits you may use the whole numbers from -3 to 3. (Three bits can name eight values. This simple method leaves one unused, so that both sides are equal.)
---
The largest is 0.90, so one step is 0.90 / 3 = 0.30. In steps: 3, -1, 0.4, -2.4. Rounded: **3, -1, 0, -2**. Back again: 0.90, -0.30, **0.00**, **-0.60**. Two weights are exact, two have moved, by 0.12 each. The error is never more than half a step.
:::

Now the whole model. The rounded weights are put back as ordinary numbers, so that the same program can run and you see the damage alone.

```python run type hl=12-14
import torch
import torch.nn.functional as F
from corpus import stories
from minnow import load, tokenizer, say

torch.set_grad_enabled(False)
tok = tokenizer()
texts = [[0] + tok.encode(s).ids + [0] for s in stories(60, seed=99)]

def squeeze(m, bits):
    for p in m.parameters():
        if p.dim() == 2:                          # tables, not the norms
            step = p.abs().amax(1, keepdim=True) / (2 ** (bits - 1) - 1)
            p.copy_((p / step).round() * step)
    return m

def loss(m):
    total = sum(F.cross_entropy(m(torch.tensor([t[:-1]]))[0],
                torch.tensor(t[1:]), reduction="sum") for t in texts)
    return total.item() / sum(len(t) - 1 for t in texts)

print(f"32 bits  loss {loss(load()):.3f}")
for bits in (8, 4, 3, 2):
    m = squeeze(load(), bits)
    print(f"{bits:2} bits  loss {loss(m):.3f} ",
          say(m, tok, "One morning, Asha", 9)[17:])
```

Down to 4 bits the loss hardly moves. The text takes another road after a few words, because a tiny change is enough to turn a close choice, but it is as good a story. At 3 bits the loss is clearly worse, though the text still looks right. At 2 bits only three marks are left (-1, 0 and 1), and nothing sensible remains.

::: widget fewer-bits
The same on this page, with the real weights. Watch the text at 3 and at 2 bits.
:::

## What you gain

Half the bits is half the file, half the memory, and up to twice the [speed limit](@speed-limit) for one person, because half as many bytes travel for each token. For a model with 8 billion weights: 16 GB in 16 bits, 8 GB in 8 bits, 4 GB in 4 bits, plus a little for the scales.

With many 4-bit formats the calculation itself still uses larger numbers. The stored weights are turned back into 16-bit ones a moment before they are used. So this helps writing, where memory is the limit, more than reading. Newer chips can also calculate directly with some small formats. You meet them in [the next lesson](@quant-formats).

::: idea Share the scale with few
A row with one very large weight gets large steps, and all its small weights fall to zero. So real formats keep one scale for a small group of weights, often 32 or 128, and not for a whole row. More scales cost a little space and save much quality.
:::

::: predict One weight in a row of 64 is more than ten times larger than all the others. How bad is 4-bit rounding with one scale for the row, and with one scale for each 16?
```python run
import torch

torch.manual_seed(0)
row = torch.randn(64); row[5] = 30.0

def error(x, group, bits=4):
    g = x.view(-1, group)
    step = g.abs().amax(1, keepdim=True) / (2 ** (bits - 1) - 1)
    back = (g / step).round() * step
    return (back - g).abs().mean().item(), (back == 0).float().mean().item()

for group in (64, 16):
    e, zero = error(row, group)
    print(f"one scale for {group}: mean error {e:.2f}, {zero:.0%} became zero")
```
---
With one scale the outlier wipes out nearly the whole row. With four scales it only harms its own group. Outliers are the reason for most of the clever methods: LLM.int8() finds the few numbers that become very large while the model runs, and calculates that part in 16 bits. AWQ protects the 1% of weights that matter most. GPTQ corrects later weights for the error of the earlier ones.
:::

::: trap "4 bits is always fine"
The result depends on the model, the method and your job. Small models have less to spare than large ones. A chat can look perfect while sums, code or a less common language get worse. Run [your own test](@own-test) on the quantised file, not on the original.
:::

::: exercise Which part suffers?
Squeeze only the embedding table to 3 bits, then only the rest. Which one harms Minnow more?
---
```python run
import torch
import torch.nn.functional as F
from corpus import stories
from minnow import load, tokenizer

torch.set_grad_enabled(False)
tok = tokenizer()
texts = [[0] + tok.encode(s).ids + [0] for s in stories(60, seed=99)]
for part in ("nothing", "embedding", "blocks"):
    m = load()
    for name, p in m.named_parameters():
        if p.dim() == 2 and part == ("embedding" if "embed" in name else "blocks"):
            step = p.abs().amax(1, keepdim=True) / 3
            p.copy_((p / step).round() * step)
    total = sum(F.cross_entropy(m(torch.tensor([t[:-1]]))[0],
                torch.tensor(t[1:]), reduction="sum") for t in texts)
    print(f"{part:10} {total.item() / sum(len(t) - 1 for t in texts):.3f}")
```
The two are close: 0.336 and 0.340. But the embedding table holds only 15% of the weights, so each of them matters far more. Minnow also uses that table twice, at the entrance and at the exit. A common choice is therefore to keep such a table in more bits and squeeze the rest.
:::

::: quiz Why can a model survive such rough rounding?
- [ ] Because most weights are never used
- [x] Because each result is a sum of many products, and small errors mostly cancel
- [ ] Because the model is trained again after rounding
---
Nothing was trained again here. Errors go up and down at random, and in a long sum they largely balance. When the steps become as large as the weights themselves, that stops working.
:::

::: recap
- Quantising stores the number of steps for each weight, and one scale for a group.
- For Minnow, 8 and 4 bits cost almost nothing, 3 bits a bit, 2 bits everything.
- Fewer bits means less memory and faster writing.
- Test the quantised file with your own questions.
:::
