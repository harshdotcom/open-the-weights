---
title: Each token thinks alone
lead: "After looking around, every token goes through the same small network by itself. Most weights of a model sit here. You switch it off and see facts disappear."
docs: "GLU Variants Improve Transformer (SwiGLU) | https://arxiv.org/abs/2002.05202; Transformer Feed-Forward Layers Are Key-Value Memories | https://arxiv.org/abs/2012.14913"
---
::: strip
```fig h=280 alt="A token's 64 numbers go through two tables to 176 numbers each. The first set opens or closes gates for the second, and a third table brings the result back to 64 numbers."
t(180, 22, '64 numbers of one token', {size:14, c:'soft'}); box(116, 32, 128, 20, '', {fill:'neg'});
arrow([150, 56], [92, 90], {}); arrow([210, 56], [268, 90], {});
t(92, 110, 'gate', {b:true, c:'hot'}); t(268, 110, 'content', {b:true});
grid(14, 120, [[.9, .05, .05, .8, .05, .1, .05, .9]], {cw:19.5, ch:22}); grid(190, 120, [[-.7, .8, .5, .6, -.9, .4, .7, -.3]], {cw:19.5, ch:22});
arrow([92, 146], [140, 176], {}); arrow([268, 146], [220, 176], {}); t(180, 172, 'x', {size:20, mono:true});
grid(102, 184, [[-.63, .04, .02, .48, -.04, .04, .03, -.27]], {cw:19.5, ch:22}); arrow([180, 210], [180, 236], {}); box(116, 239, 128, 20, '', {fill:'pos'}); t(180, 276, '64 numbers to add', {size:14, c:'soft'});
```
Two tables make 176 numbers each (8 are drawn). The gate decides which of the content numbers get through.

```fig h=280 alt="Bars: with everything on, Minnow gets 160 of 160 facts right. Without its feed-forward layers 5, without its attention layers 46."
t(180, 28, 'facts that Minnow gets right', {b:true}); t(180, 50, 'of 160', {size:14, c:'soft'});
bars(10, 74, [['whole model', 160, 'neg'], ['no attention', 46, 'hot'], ['no feed-forward', 5, 'pos']], {w:170, lw:122, rh:52});
t(180, 258, 'foods, animals, jobs, colours', {size:14, c:'soft'});
```
Without the feed-forward layers, almost nothing that Minnow knows about its village is left.
:::

## Look around, then work on it

Attention moves things between tokens. It mixes, but it hardly calculates: apart from the shares, everything in it is a weighted sum. The second half of each block does the opposite. The **feed-forward layer** (also called MLP) lets no token see another. It takes one row, works on it, and returns a row of the same size.

It does three things: widen, choose, narrow.

1. **Widen.** Two tables turn 64 numbers into 176, twice.
2. **Choose.** One of the two results goes through a curve and becomes a gate. Gate times content, number by number.
3. **Narrow.** A third table brings 176 numbers back to 64.

The curve is called SiLU: x times sigmoid(x). Far below zero it gives about 0, far above zero it returns nearly x itself. So a gate is either shut, or open by an amount. The whole layer is known as **SwiGLU**.

::: hand One open gate, one shut
A token has the numbers [2, 1]. The gate table has the rows [1, 2] and [-3, 2]. The content table has the rows [1, 1] and [0, 5]. SiLU(4) = 3.93 and SiLU(-4) = -0.07. What are the two products?
---
Gates: 1x2 + 2x1 = 4, and -3x2 + 2x1 = -4. After the curve: 3.93 and -0.07.

Content: 1x2 + 1x1 = 3, and 0x2 + 5x1 = 5.

Products: 3.93 x 3 = **11.79** and -0.07 x 5 = **-0.35** (with more digits: 11.78 and -0.36). The second content number was larger, but its gate was shut.
:::

```python run type hl=8
import torch
import torch.nn.functional as F
from minnow import load

x = torch.tensor([2., 1.])
gate = torch.tensor([[1., 2.], [-3., 2.]])
up = torch.tensor([[1., 1.], [0., 5.]])
print("by hand:", (F.silu(gate @ x) * (up @ x)).round(decimals=2))

mlp = load().model.layers[0].mlp
x = torch.randn(64, generator=torch.Generator().manual_seed(0))
W = {n: p for n, p in mlp.named_parameters()}
mine = W["down_proj.weight"] @ (F.silu(W["gate_proj.weight"] @ x)
                                * (W["up_proj.weight"] @ x))
print("same as Minnow's layer:", torch.allclose(mine, mlp(x), atol=1e-5))
```

Why the curve and the gate? Without them, only widening and narrowing would be left, and two tables in a row are one table, because a product of matrices is a matrix. The choice makes the layer able to do things like "if this and that, then...".

## Most of the weights are here

The two wide tables and the way back are large. In Minnow they hold 135,168 of the 217,664 weights, which is 62%. In Qwen3-8B the same sum gives 66%. When people speak of the size of a model, they mostly speak of feed-forward layers.

## What is stored in there

Give Minnow 160 facts to finish: food, animal, job and colour for each of the 40 people. Then set the output of one kind of layer to zero and ask again.

```python run
from minnow import load, tokenizer
from corpus import PEOPLE
import torch

tok, facts = tokenizer(), []
for a, (_, _, food, animal, job, colour) in PEOPLE.items():
    for text, answer in ((f"{a} is a", job), (f"{a} has", animal),
                         (f"{a} wears a", colour), (f"Someone gave {a} some", food)):
        facts.append((torch.tensor([tok.encode(text).ids]),
                      tok.encode(" " + answer).ids[0]))

@torch.no_grad()
def right(part=None, blocks=()):
    m = load()
    for b in blocks:
        layer = getattr(m.model.layers[b], part or "mlp")
        (layer.down_proj if part == "mlp" else layer.o_proj).weight.zero_()
    return sum(int(m(x)[0, -1].argmax()) == y for x, y in facts)

print("everything on:", right())
for part in ("mlp", "self_attn"):
    print(f"{part:9} off in block 1, 2, 3, 4:", [right(part, [b]) for b in range(4)],
          " in all:", right(part, range(4)))
```

Only the first piece of each answer is checked. Taking the feed-forward layer out of block 1 costs far more facts than taking the attention out. In block 2 it is the other way round, by a little: there the attention matters more. The rough picture: attention brings the name to the right place, and the feed-forward layers know what goes with the name.

Research on larger models points the same way. One study found that these layers work like a memory, with patterns that wake up and add something to the guess. [Another](https://arxiv.org/abs/2202.05262) located facts in the middle feed-forward layers of a GPT model and changed single facts there.

::: trap "So there is one cell for each fact"
Facts are not in a list that you can open. Each of the 176 numbers takes part in many things, and each fact uses many numbers. Attention matters for facts as well: without it, 46 of 160 are left. "Feed-forward layers store facts" is a useful half of the truth.
:::

## A number that wakes up for food

Sometimes one of the 176 numbers does have a clear habit. This one sits in block 3.

```python run
from minnow import load, tokenizer
import torch

m, tok = load(), tokenizer()
got = []
m.model.layers[2].mlp.down_proj.register_forward_hook(
    lambda layer, inp, out: got.append(inp[0][0]))
for text in ("Asha likes mangoes very much.", "Dev ate rice that night.",
             "Ravi found a red ball."):
    ids = tok.encode(text).ids
    with torch.no_grad():
        m(torch.tensor([ids]))
    print("  ".join(f"{tok.decode([i]).strip()} {round(v)}"
                    for i, v in zip(ids, got[-1][:, 64].tolist())))
```

It stays near zero and jumps at the end of "mangoes" and of "rice". For the ball it stays asleep. Numbers with such a clear habit are the exception. Most answer to a mixture that has no name.

::: exercise Prove that tokens don't talk here
Run the feed-forward layer of block 1 on five random rows, then change the last row and run it again. Compare the first four results.
---
```python run
import torch
from minnow import load

torch.manual_seed(0)
mlp, x = load().model.layers[0].mlp, torch.randn(5, 64)
before = mlp(x)
x[4] = torch.randn(64)
print("rows that changed:", ((mlp(x) - before).abs().sum(-1) > 0).tolist())
```
Only the last one. This has a practical side: the layer can work on any number of tokens at once, and none has to wait for another.
:::

::: quiz What would happen if you removed the curve (SiLU) and the gate from the layer?
- [ ] The layer could no longer see the other tokens
- [x] It could be replaced by a single table and would add nothing new
- [ ] It would become slower
---
It never sees other tokens anyway. Widening and narrowing with nothing in between is a matrix times a matrix, which is one matrix. The choosing step is what makes the width useful.
:::

::: recap
- The feed-forward layer works on each token alone: widen, choose, narrow.
- A gate per number decides what gets through.
- About two thirds of a plain model's weights are here.
- Much of what a model knows depends on it, but no single number holds a fact.
:::
