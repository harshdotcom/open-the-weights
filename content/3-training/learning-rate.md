---
title: How long should a step be?
lead: "The learning rate is the first setting to check when a training run goes wrong. You see three of them on the same model, and learn the shape that almost every real run uses."
docs: SmolLM3, training settings | https://huggingface.co/blog/smollm3
---
::: strip
```fig h=220 alt="Small steps creep down a bowl and do not arrive."
t(180, 24, 'too short', {b:true}); const X = x => 180 + x * 42, Y = x => 190 - (x * x) * 9.5; path('M' + range(81, i => { const x = -4 + i * .1; return X(x).toFixed(1) + ' ' + Y(x).toFixed(1); }).join('L'), {c:'neg'});
let x = -3.6; for (let i = 0; i < 7; i++) { dot(X(x), Y(x), i ? 4.5 : 6, i ? 'pos' : 'hot'); x -= .035 * 2 * x; } t(180, 100, 'still far away', {c:'soft', size:14});
```
Safe, and slow. You pay for hours in which little happens.

```fig h=220 alt="Middle steps reach the bottom of the bowl in a few steps."
t(180, 24, 'about right', {b:true}); const X = x => 180 + x * 42, Y = x => 190 - (x * x) * 9.5; path('M' + range(81, i => { const x = -4 + i * .1; return X(x).toFixed(1) + ' ' + Y(x).toFixed(1); }).join('L'), {c:'neg'});
let x = -3.6; for (let i = 0; i < 7; i++) { dot(X(x), Y(x), i ? 4.5 : 6, i ? 'pos' : 'hot'); const n = x - .22 * 2 * x; if (i < 6) line(X(x), Y(x), X(n), Y(n), {c:'pos', sw:1.6}); x = n; } t(180, 100, 'there in 6 steps', {c:'soft', size:14});
```
Long steps where it is steep, short ones near the bottom.

```fig h=220 alt="Long steps jump over the bottom and climb the other side, higher each time."
t(180, 24, 'too long', {b:true}); const X = x => 180 + x * 42, Y = x => 190 - (x * x) * 9.5; path('M' + range(81, i => { const x = -4 + i * .1; return X(x).toFixed(1) + ' ' + Y(x).toFixed(1); }).join('L'), {c:'neg'});
let x = -1.5; for (let i = 0; i < 5; i++) { dot(X(x), Y(x), i ? 4.5 : 6, i ? 'pos' : 'hot'); const n = x - 1.12 * 2 * x; if (i < 4) line(X(x), Y(x), X(n), Y(n), {c:'pos', sw:1.6}); x = n; } t(180, 212, 'higher each time', {c:'soft', size:14});
```
Every step jumps over the valley and lands higher than before.
:::

The **learning rate** is the number that a step is multiplied with. The slope and the optimiser choose the direction, you choose this. Play with it first:

::: widget descent
Press "Ten steps" with a rate of 0.05, then go back to the start and try 1, then about 8. The first has hardly moved, the second arrives, the third leaves the picture.
:::

## Three rates on a real model

```python run
import torch, torch.nn.functional as F
from corpus import stories
from minnow import Minnow, tokenizer

tok = tokenizer()
data = torch.tensor([t for s in stories(2000) for t in tok.encode(s).ids + [0]])
print("step        0    20    40    60    79")
for rate in [3e-5, 3e-3, 3e-1]:
    torch.manual_seed(0)
    model, seen = Minnow(), []
    opt = torch.optim.AdamW(model.parameters(), lr=rate)
    for step in range(80):
        at = torch.randint(len(data) - 64, (16,))
        rows = torch.stack([data[i:i + 65] for i in at])
        loss = F.cross_entropy(model(rows[:, :-1]).flatten(0, 1),
                               rows[:, 1:].flatten())
        opt.zero_grad(); loss.backward(); opt.step()
        seen.append(loss.item())
    print(f"{rate:<8}", *[f"{seen[i]:5.2f}" for i in (0, 20, 40, 60, 79)])
```

At 0.00003 the model learns, but far too slowly. At 0.3 the loss falls at once and then sticks near 4.9. That is the level of a model that only knows how common each token is: the steps are so long that nothing finer survives. The dangerous part is that this run **looks** alive. No error, no strange number, only a curve that goes flat too early.

A good rate depends on the size of the model, the optimiser and the batch. Minnow likes 0.003. SmolLM3, with 3 billion weights, used [0.0002](https://huggingface.co/blog/smollm3). In general, larger models want a smaller rate.

## The rate changes during the run

At the start the weights are random and the optimiser's means are empty, so its first directions are poor. Near the end the model is close to the bottom, and long steps only shake it. So nearly every run uses a **schedule**.

```fig w=360 h=250 alt="The learning rate of the real Minnow run rises for 100 steps to 0.003 and then falls in a smooth curve to 0.00015 at step 5,000."
const f = s => 3 * Math.min(1, (s + 1) / 100) * (.5 * (1 + Math.cos(Math.PI * s / 5000)) * .95 + .05), q = plot(58, 40, 282, 150, [{p: [0, 25, 50, 75, 99, ...range(50, i => 100 + i * 100)].map(s => [s, f(s)]).filter(p => p[0] <= 5000), c:'pos', sw:3}], {x0:0, x1:5000, y0:0, y1:3.2, xt:[[0, '0'], [2500, '2,500'], [5000, '5,000']], yt:[[0, '0'], [1.5, '0.0015'], [3, '0.003']], xl:'step', yl:'learning rate'});
t(74, 158, 'warm-up:\n100 steps', {a:'start', size:14, c:'soft'}); t(228, 82, 'then a slow fall\n(cosine)', {a:'start', size:14, c:'soft'});
```

This is the schedule of the real Minnow run, which you start yourself in the [next lesson](@train-minnow). SmolLM3 warmed up for 2,000 steps, then kept its rate, and let it fall to zero only in the last tenth.

## The batch decides how noisy a slope is

A slope from 1 piece of text says what is good for that piece. A slope from 64 pieces is closer to what is good for all. How much closer? Compare small batches with a very large one.

```python run
import torch, torch.nn.functional as F
from corpus import stories
from minnow import load, tokenizer

tok, model = tokenizer(), load("checkpoints/step-200")
data = torch.tensor([t for s in stories(2000) for t in tok.encode(s).ids + [0]])

def gradient(size):
    at = torch.randint(len(data) - 64, (size,))
    rows = torch.stack([data[i:i + 65] for i in at])
    model.zero_grad()
    F.cross_entropy(model(rows[:, :-1]).flatten(0, 1), rows[:, 1:].flatten()).backward()
    return torch.cat([p.grad.flatten() for p in model.parameters()])

torch.manual_seed(0)
best = gradient(512)
for size in [1, 4, 16, 64]:
    off = [(gradient(size) - best).norm() / best.norm() for _ in range(6)]
    print(f"batch of {size:2}: the error is {sum(off) / 6:.1f} times the slope itself")
```

Four times the text gives about half the error. That follows from the square root: noise falls with the root of the batch size. So a larger batch allows longer steps, but not for free: past some size you pay four times the work for a slope that was already good enough.

::: idea If a run goes wrong, look here first
Loss jumps up or becomes `nan`: divide the rate by 3. Loss falls evenly but very slowly: multiply it by 3. Change nothing else at the same time.
:::

::: trap Copying the rate and changing the batch
A rate from a recipe belongs to the batch size of that recipe. If your GPU holds only a quarter of that batch, the slopes are twice as noisy, and the same rate can be too high. Lower the rate, or [collect slopes over four small batches](@save-memory) before each step.
:::

::: exercise Write the schedule
Write a function that gives the rate for a step: 100 steps of warm-up to 0.003, then half a cosine down to 5% of it at step 5,000. Print it for steps 0, 50, 100, 2500 and 4999.
---
```python run
import math

def rate(step, top=3e-3, warm=100, total=5000, floor=0.05):
    up = min(1, (step + 1) / warm)
    down = 0.5 * (1 + math.cos(math.pi * step / total))
    return top * up * (floor + (1 - floor) * down)

for s in [0, 50, 100, 2500, 4999]:
    print(f"step {s:4}: {rate(s):.6f}")
```
:::

::: quiz A run falls quickly to a loss of 4.9 and then stays flat for hours. A small test with a rate 30 times lower goes below 4 in 100 steps. What was wrong?
- [ ] The model is too small
- [x] The learning rate was too high
- [ ] The data was used up
---
Steps that are too long cannot enter the narrow valleys where the finer rules are learned. A flat line is not always "finished". Try a lower rate before you blame the model or the data.
:::

::: recap
- Too low wastes time, too high sticks or explodes. Test three rates, each ten times the last, on a short run.
- Most runs warm up, then let the rate fall.
- Four times the batch gives half the noise in the slope.
- A rate belongs to a batch size, an optimiser and a model size.
:::
