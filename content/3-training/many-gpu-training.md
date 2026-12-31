---
title: One training run, thousands of GPUs
lead: "A large model fits on no single GPU, and one GPU would need thousands of years. There are five ways to cut the work, and each sends something different over the wires."
docs: The Llama 3 Herd of Models | https://arxiv.org/pdf/2407.21783; ZeRO | https://arxiv.org/abs/1910.02054; PyTorch FSDP | https://arxiv.org/abs/2304.11277
---
::: strip
```fig h=250 alt="81 small blocks, one of them marked: Llama 3.1 405B needs 6,480 GB in training, one H100 has 80 GB."
t(180, 24, 'Llama 3.1 405B while it trains', {b:true});
for (let i = 0; i < 81; i++) box(38 + (i % 9) * 32, 40 + Math.floor(i / 9) * 17, 27, 13, '', {fill: i ? 'neg' : 'hot', r:3});
t(180, 214, 'yellow: one H100, 80 GB', {c:'hot', size:14}); t(180, 236, 'all 81: 6,480 GB, only to hold it', {c:'soft', size:14});
```
Weights, slopes and two optimiser numbers, 4 bytes each: 16 bytes per weight. It takes 81 GPUs before the first token is read.

```fig h=250 alt="The way out of a GPU gets slower: own memory 3,350 GB per second, to a neighbour GPU 450, to the network 50."
t(180, 24, 'GB per second, H100', {b:true});
bars(6, 50, [['own memory', 3350, 'neg'], ['GPU to GPU', 450, 'pos'], ['to other servers', 50, 'hot']], {w:150, lw:130, rh:52, size:14, fmt:v => v.toLocaleString('en-US')});
t(180, 232, 'send little, and send it to a neighbour', {size:14, c:'soft'});
```
The two lower bars are speeds in one direction. Every good plan keeps traffic off the slow wires.
:::

## Five ways to cut

::: steps Four GPUs, five plans
```fig h=250 alt="Data parallel: each of four GPUs holds all four layers and reads its own text."
t(180, 24, 'copy the model, split the text', {b:true});
for (let g = 0; g < 4; g++) { box(16 + g * 84, 40, 76, 120, '', {}); for (let l = 0; l < 4; l++) box(24 + g * 84, 48 + l * 27, 60, 21, '', {fill:'neg', r:4}); box(24 + g * 84, 172, 60, 28, 'text ' + (g + 1), {fill:'sand', size:13.5}); }
t(180, 232, 'they share: slopes', {c:'pos', b:true});
```
**Data parallel.** Every GPU has the whole model and its own piece of the batch. In every step they average their slopes, and then all copies move their weights in the same way. Simple and fast, as long as the model fits on one GPU.

```fig h=250 alt="Sharded data parallel: each GPU stores a quarter of every layer and borrows the rest for a moment."
t(180, 24, 'split the text, and the storage', {b:true});
for (let g = 0; g < 4; g++) { box(16 + g * 84, 40, 76, 120, '', {}); for (let l = 0; l < 4; l++) { box(24 + g * 84, 48 + l * 27, 60, 21, '', {fill:'n', c:'soft', dash:true, r:4}); box(24 + g * 84 + g * 15, 48 + l * 27, 15, 21, '', {fill:'neg', r:3}); } box(24 + g * 84, 172, 60, 28, 'text ' + (g + 1), {fill:'sand', size:13.5}); }
t(180, 232, 'they share: weights, then slopes', {c:'pos', b:true});
```
**Sharded** (ZeRO, FSDP). Each GPU stores a quarter of the weights, slopes and optimiser numbers. For each layer it borrows the other three quarters for a moment, then forgets them.

```fig h=250 alt="Tensor parallel: every layer is cut across four GPUs, all read the same text."
t(180, 24, 'cut every layer', {b:true});
for (let g = 0; g < 4; g++) { box(16 + g * 84, 40, 76, 120, '', {}); for (let l = 0; l < 4; l++) box(24 + g * 84 + g * 15, 48 + l * 27, 15, 21, '', {fill:'neg', r:3}); } box(16, 172, 328, 28, 'the same text', {fill:'sand', size:14});
t(180, 232, 'they share: results, in every layer', {c:'pos', b:true});
```
**Tensor parallel.** Each table is cut into strips. Each GPU computes with its strip, and the partial results are put together in every layer. A lot of traffic, so it usually stays inside one server.

```fig h=250 alt="Pipeline parallel: each GPU has one layer and passes the result on."
t(180, 24, 'one group of layers for each', {b:true});
for (let g = 0; g < 4; g++) { box(16 + g * 84, 40, 76, 120, '', {}); box(24 + g * 84, 48 + g * 27, 60, 21, '', {fill:'neg', r:4}); }
for (let g = 0; g < 3; g++) arrow([84 + g * 84, 59 + g * 27], [107 + g * 84, 85 + g * 27], {c:'pos', sw:2.4});
box(16, 172, 76, 28, 'text in', {fill:'sand', size:13.5}); box(268, 172, 76, 28, 'loss out', {fill:'hot', size:13.5}); t(180, 232, 'they share: results, once per group', {c:'pos', b:true});
```
**Pipeline.** The layers are spread like stations in a factory. Little traffic, but a station waits when no work arrives, so several small batches are in the line at the same time.

```fig h=250 alt="Expert parallel: the experts of a layer live on different GPUs, tokens travel to them."
t(180, 24, 'experts on different GPUs', {b:true});
for (let g = 0; g < 4; g++) { box(16 + g * 84, 40, 76, 74, '', {}); box(24 + g * 84, 50, 60, 24, 'expert', {fill:'neg', size:13.5, r:4}); box(24 + g * 84, 80, 60, 24, 'expert', {fill:'neg', size:13.5, r:4}); }
const T = tokens(66, 166, ['Zoya', ' has', ' a', ' horse'], {fill:'card', size:14, gap:8}); [[0, 1], [1, 0], [2, 3], [3, 2]].forEach(([i, g]) => arrow(T[i].t, [54 + g * 84, 117], {c:'pos', sw:1.8}));
t(180, 232, 'they share: tokens, there and back', {c:'pos', b:true});
```
**Expert parallel**, for [mixtures of experts](@experts). Each token travels to the GPUs that hold its experts and comes back.
:::

Large runs combine them. Llama 3.1 405B used [tensor, pipeline and sharded data parallel together](https://arxiv.org/pdf/2407.21783), and also cut long texts into parts (context parallel), on up to 16,000 H100s.

## Is the result the same?

For data parallel you can check it without any GPU. Two copies of Minnow each read half of a batch. Average their slopes and compare with one model that read it all.

```python run hl=17-19
import torch, torch.nn.functional as F
from corpus import stories
from minnow import load, tokenizer

tok = tokenizer()
ids = [t for s in stories(40, seed=5) for t in tok.encode(s).ids + [0]]
rows = torch.tensor(ids[:16 * 65]).view(16, 65)

def slopes(model, rows):
    model.zero_grad()
    F.cross_entropy(model(rows[:, :-1]).flatten(0, 1), rows[:, 1:].flatten()).backward()
    return torch.cat([p.grad.flatten() for p in model.parameters()])

names = ["checkpoints/step-200"] * 2            # two "GPUs", same weights
one = slopes(load(names[0]), rows)

a = slopes(load(names[0]), rows[:8])            # GPU 1 reads the first half
b = slopes(load(names[1]), rows[8:])            # GPU 2 reads the second half
together = (a + b) / 2                          # this is sent over the wire
print("largest slope:     ", f"{one.abs().max().item():.4f}")
print("largest difference:", f"{(one - together).abs().max().item():.8f}")
print("numbers sent by each GPU:", f"{a.numel():,}")
```

The same slopes, apart from rounding. The price is the last line: in every step each of the two GPUs sends as many numbers as the model has weights. For 8 billion weights in BF16 that is 16 GB: at best 0.04 seconds at 450 GB/s, and 0.32 seconds at 50 GB/s. With many GPUs, the usual method (passing pieces round a ring) sends almost twice as much.

## Something always breaks

::: case 419 stops in 54 days
Meta counted what went wrong while Llama 3 405B trained. In [a period of 54 days](https://arxiv.org/pdf/2407.21783) the job stopped 466 times, 419 of them unplanned. About 78% of these had to do with hardware, and GPUs were the largest group. Still, more than 90% of the time was useful training, because restarts were automatic.
:::

One stop every three hours. If a restart meant starting from zero, no large model would exist. So the run writes a [checkpoint](@optimiser) often: weights, optimiser numbers, step. How often is best?

```python run
stops, days = 419, 54
hours = days * 24 / stops
print(f"one unplanned stop every {hours:.1f} hours")

save = 2 / 60                       # writing takes 2 minutes (our assumption)
for every in [0.1, 0.25, 0.5, 1, 3]:
    writing = save / every          # share of time lost to saving
    redoing = every / 2 / hours     # on average half a period is lost at a stop
    print(f"save every {every:4} h: {writing + redoing:5.1%} of the time is lost")
```

Too often and you only save, too rarely and you do much work twice. For a rented [spot GPU](@provider-prices) that can be taken away at any moment, the same sum applies to you.

::: trap Two GPUs, half the time
Eight GPUs are almost never eight times as fast. They wait for each other, for the wires and for data. The early Megatron-LM paper reported [76% efficiency on 512 GPUs](https://arxiv.org/abs/1909.08053). Measure tokens per second with 1, 2 and 4 GPUs before you pay for 8.
:::

::: exercise Which cut?
You have one server with 8 GPUs of 80 GB. (a) Fine-tune a model whose training needs 60 GB. (b) One whose training needs 300 GB. (c) One GPU is enough for the memory, but the run takes 6 days. What do you choose?
---
(a) It fits on one GPU. Use one, or data parallel if you are in a hurry. (b) It does not fit, but 300 GB are fine for the 640 GB of the server: sharded (FSDP). (c) Data parallel, a copy on each GPU. Begin with the simplest plan that fits. Tensor and pipeline cuts are for models that outgrow a whole server.
:::

::: quiz What do the GPUs send each other in plain data parallel training?
- [x] Slopes, once in every step
- [ ] Text, so that all have read everything
- [ ] The results of every layer
---
Each GPU has the full model and its own text. Only the averaged slopes are needed to keep all copies equal.
:::

::: recap
- Data parallel copies the model. Sharded also splits the storage. Tensor cuts layers, pipeline groups them, expert parallel spreads the experts.
- Heavy traffic belongs inside a server, light traffic may go between servers.
- Data parallel gives the same slopes as one big batch.
- Large runs stop every few hours. Checkpoints and automatic restarts are part of the design.
:::
