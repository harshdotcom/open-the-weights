---
title: From a slope to a step
lead: "The gradient says which way each weight should go. The optimiser decides how far. You race three of them on the same model and count the memory that the winner needs."
docs: Decoupled Weight Decay Regularization (AdamW) | https://arxiv.org/abs/1711.05101; Muon, an optimizer for hidden layers | https://kellerjordan.github.io/posts/muon/
---
::: strip
```fig h=270 alt="Loss of three optimisers over 100 steps: AdamW falls below 1.4, the two others stay near 5."
const A = [6.26, 5.08, 4.55, 3.88, 3.15, 2.57, 2.14, 1.89, 1.57, 1.37], S = [6.26, 5.54, 5.41, 5.27, 5.2, 5.09, 5.04, 5.01, 4.88, 4.9], M = [6.26, 5.18, 5.08, 5.04, 4.97, 4.9, 4.87, 4.89, 4.88, 4.89], f = a => a.map((v, i) => [i * 10, v]);
const q = plot(44, 40, 296, 175, [{p:f(S), c:'sand'}, {p:f(M), c:'neg'}, {p:f(A), c:'pos', sw:3.5}], {x0:0, x1:92, y0:0, y1:6.8, xt:[[0, '0'], [50, '50'], [90, '90']], yt:[[0, '0'], [2, '2'], [4, '4'], [6, '6']], xl:'step', yl:'loss'});
t(338, 76, 'SGD', {a:'end', c:'sand', size:14}); t(338, 131, 'SGD with momentum', {a:'end', c:'neg', size:14}); t(214, 188, 'AdamW', {a:'end', c:'pos', b:true, size:14.5});
```
The same Minnow, the same 100 batches of text, three ways to use the slopes.

```fig h=270 alt="In a long narrow valley plain steps zigzag and do not arrive, steps scaled for each weight reach the middle."
const f = (x, y) => [180 + x * 38, 128 + y * 58]; t(180, 24, 'a long, narrow valley', {b:true});
for (const k of [.5, 1.1, 1.8, 2.6, 3.4]) ring(180, 128, k * 45, {ry:k * 19, c:'line'});
let p = [-3.7, .95], a = [p]; for (let i = 0; i < 12; i++) { p = [p[0] - .19 * p[0] * .5, p[1] - .19 * p[1] * 9.6]; a.push(p); } 
let q = [-3.7, .95], v = [0, 0], s = [0, 0], b = [q]; for (let i = 1; i < 11; i++) { const g = [q[0] * .5, q[1] * 9.6]; v = v.map((z, j) => .6 * z + .4 * g[j]); s = s.map((z, j) => .8 * z + .2 * g[j] ** 2); q = q.map((z, j) => z - .42 * (v[j] / (1 - .6 ** i)) / Math.sqrt(s[j] / (1 - .8 ** i))); b.push(q); }
const d = z => 'M' + z.map(w => f(...w).map(n => n.toFixed(1)).join(' ')).join('L');
path(d(a), {c:'sand', sw:2}); path(d(b), {c:'pos', sw:3}); dot(...f(-3.7, .95), 6, 'hot'); dot(180, 128, 5, 'ink');
t(36, 236, 'one step size: zigzag', {a:'start', c:'sand', size:14}); t(36, 258, 'a step size for each weight', {a:'start', c:'pos', size:14});
```
Some directions are steep, others almost flat. One step size cannot suit both.
:::

## Three ideas, one on top of the other

**1. Step against the slope.** This is stochastic gradient descent, **SGD**: `weight -= rate * slope`. "Stochastic" means that each slope comes from a small random part of the text.

**2. Remember the direction.** One batch is noisy. Keep a running mean of the last slopes and step along that. This is **momentum**: noise cancels, a steady direction adds up.

**3. Give each weight its own step size.** Some weights have slopes a thousand times larger than others. **Adam** also keeps a running mean of the *squared* slopes, and divides by its root. A weight with small slopes then takes steps as large as one with big slopes.

**AdamW** is Adam with one repair: it pulls every weight a tiny bit towards zero in a separate step (weight decay). It is the usual choice for language models today.

```python run hl=4-8
def adam_step(slopes, rate=0.003, b1=0.9, b2=0.95):
    mean, square, moved = 0.0, 0.0, 0.0
    for t, g in enumerate(slopes, 1):
        mean = b1 * mean + (1 - b1) * g
        square = b2 * square + (1 - b2) * g * g
        # early on both means are too small, so they are corrected
        m, s = mean / (1 - b1 ** t), square / (1 - b2 ** t)
        moved -= rate * m / (s ** 0.5 + 1e-8)
    return moved

for name, g in [("tiny slope", 0.001), ("huge slope", 10.0)]:
    print(f"{name}: SGD moves {-0.1 * g * 3:8.4f}   "
          f"Adam moves {adam_step([g] * 3):.4f}")
print(f"slope that flips its sign: Adam moves "
      f"{adam_step([1, -1, 1, -1]):.4f}")
```

SGD moves the second weight 10,000 times further than the first. Adam moves both by three steps of 0.003. The last weight has a slope that keeps changing its sign. Four steady steps would have moved it by 0.012. It gets about a third of that, because its mean stays small.

## The race

```python run
import torch, torch.nn.functional as F
from corpus import stories
from minnow import Minnow, tokenizer

tok = tokenizer()
data = torch.tensor([t for s in stories(2000) for t in tok.encode(s).ids + [0]])
O = torch.optim
racers = {"SGD": lambda p: O.SGD(p, lr=0.1),
          "momentum": lambda p: O.SGD(p, lr=0.1, momentum=0.9),
          "AdamW": lambda p: O.AdamW(p, lr=3e-3)}

for name, make in racers.items():
    torch.manual_seed(0)                       # same start, same batches
    model, last = Minnow(), []
    opt = make(model.parameters())
    for step in range(100):
        at = torch.randint(len(data) - 64, (16,))
        rows = torch.stack([data[i:i + 65] for i in at])
        loss = F.cross_entropy(model(rows[:, :-1]).flatten(0, 1),
                               rows[:, 1:].flatten())
        opt.zero_grad(); loss.backward(); opt.step()
        last.append(loss.item())
    kept = sum(v.numel() for s in opt.state.values() for v in s.values()
               if torch.is_tensor(v) and v.dim())
    print(f"{name:9} loss {sum(last[-5:]) / 5:.2f}   numbers kept: {kept:,}")
```

A loss near 4.9 is what a model gets that knows only how common each token is. The first two are still there. They would get further with more steps and a better tuned step size, so this is not proof that SGD cannot learn. It shows why few people want to wait.

## The price is memory

Look at the last column. AdamW keeps **two** extra numbers for each of the 217,664 weights: the mean and the squared mean. During training the memory holds, for each weight:

```fig w=360 h=190 alt="Four equal blocks of 32 GB for a model of 8 billion weights: weights, slopes, mean, squared mean."
t(180, 26, '8 billion weights, 4 bytes for each number', {size:14.5, b:true});
[['weights', 'neg'], ['slopes', 'pos'], ['mean', 'sand'], ['squares', 'sand']].forEach(([s, c], i) => box(16 + i * 83, 50, 78, 76, s, {fill:c, sub:'32 GB', size:14}));
under(16, 136, 343, '128 GB, before any text is read');
```

That is 16 bytes per weight when every number has 4 bytes. The weights alone take 32 GB, and to train them this way you need four times as much. This sum is behind most tricks in [part 5](@full-tuning): fewer bits, and [training only a thin extra layer](@lora-idea).

::: note A newer one: Muon
Muon (2024) treats a table of weights as a table, not as a bag of single numbers, and evens out the strong and the weak directions of each step. It keeps one extra number per weight instead of two. A [2025 paper](https://arxiv.org/abs/2502.16982) reports that it needed about half the computing of AdamW. PyTorch has it as `torch.optim.Muon`, for tables only: embeddings and norms stay with AdamW.
:::

::: exercise Let Muon run
Train Minnow for the same 100 steps with `torch.optim.Muon` (rate 0.02) for the tables inside the blocks, and AdamW for the rest.
---
```python run
import torch, torch.nn.functional as F
from corpus import stories
from minnow import Minnow, tokenizer

tok = tokenizer()
data = torch.tensor([t for s in stories(2000) for t in tok.encode(s).ids + [0]])
torch.manual_seed(0)
model, last = Minnow(), []
table = [p for n, p in model.named_parameters() if p.dim() == 2 and "embed" not in n]
rest = [p for n, p in model.named_parameters() if p.dim() == 1 or "embed" in n]
opts = [torch.optim.Muon(table, lr=0.02), torch.optim.AdamW(rest, lr=3e-3)]
for step in range(100):
    at = torch.randint(len(data) - 64, (16,))
    rows = torch.stack([data[i:i + 65] for i in at])
    loss = F.cross_entropy(model(rows[:, :-1]).flatten(0, 1),
                           rows[:, 1:].flatten())
    model.zero_grad(); loss.backward()
    for o in opts:
        o.step()
    last.append(loss.item())
print(f"Muon and AdamW: loss {sum(last[-5:]) / 5:.2f}")
```
It gets lower than AdamW alone in the same number of steps. One tiny model and one short run are a hint, not a verdict. Each step also takes longer.
:::

::: trap Saving the weights and forgetting the optimiser
If a run stops and you load only the weights, AdamW begins with empty means, and the loss jumps. To continue a run, save the state of the optimiser and the step number too. This is also why a training checkpoint is about three times as large as the model.
:::

::: quiz Why does Adam divide by the root of the mean squared slope?
- [ ] To make the loss smaller
- [x] So that weights with small slopes and weights with large slopes take steps of similar size
- [ ] To save memory
---
Dividing a slope by its own typical size leaves mostly the direction. It costs memory, because that typical size must be stored for each weight.
:::

::: recap
- SGD: step against the slope. Momentum: step along the mean of recent slopes.
- Adam: divide by the typical size of each weight's slopes, so each weight has its own step.
- AdamW needs two extra numbers per weight: 16 bytes per weight in total with 4-byte numbers.
- To continue a run, save the optimiser together with the weights.
:::
