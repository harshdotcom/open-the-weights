---
title: Four small looks at once
lead: "One look back fetches one kind of thing. You split the numbers into groups, let each group look on its own, and catch different heads of Minnow at different jobs."
docs: Attention Is All You Need | https://arxiv.org/abs/1706.03762
---
::: strip
```fig h=280 alt="A query of 64 numbers is cut into four groups of 16. Each group makes its own shares over the earlier tokens, and the four results are joined again."
const c = ['pos', 'neg', 'hot', 'sand'];
t(180, 22, 'the query of one token: 64 numbers', {size:14, c:'soft'});
const pat = [[.1, .1, .8, .05], [.7, .1, .1, .2], [.1, .6, .1, .3], [.25, .25, .25, .25]];
range(4).forEach(h => { const x = 20 + h * 82; box(x, 32, 74, 26, '16', {fill:'card', mono:true, size:14}); arrow([x + 37, 60], [x + 37, 88], {});
  t(x + 37, 108, 'head ' + (h + 1), {size:14, b:true}); grid(x + 5, 118, [pat[h]], {cw:16, ch:44, max:.8}); arrow([x + 37, 166], [x + 37, 194], {}); box(x, 197, 74, 26, '16', {fill:'card', mono:true, size:14}); });
under(20, 228, 340, 'joined: 64 numbers again');
```
The query is cut into four groups, and so are keys and values. Each group looks back in its own way, and the results are joined.

```fig h=280 alt="A four by four map of heads. Before a food, head 1 of block 2, heads 3 and 4 of block 3 and heads 1 and 2 of block 4 look mostly at the name."
t(180, 22, 'share on the name after "some"', {size:15, b:true});
grid(100, 62, [[.62,.28,.23,.32],[.84,.38,.65,.34],[.20,.29,.88,.81],[.79,.88,.61,.55]], {cw:58, ch:44, show:2, max:1, size:14, rl:['block 1', 'block 2', 'block 3', 'block 4'], lm:false, cl:['head 1', 'head 2', 'head 3', 'head 4']});
t(180, 266, 'average over all 40 people', {size:13.5, c:'soft'});
```
Minnow must name a food for this person. Five heads put about 80% or more of their look on the name.

```fig h=280 alt="The same map for the moment before He or She. Only heads 3 and 4 of block 2 look at the name, with 99 and 98 percent."
t(180, 22, 'share on the name after "hill."', {size:15, b:true});
grid(100, 62, [[.01,.01,.01,0],[.25,.02,.99,.98],[.29,.25,.07,.16],[.16,0,.04,.24]], {cw:58, ch:44, show:2, max:1, size:14, rl:['block 1', 'block 2', 'block 3', 'block 4'], lm:false, cl:['head 1', 'head 2', 'head 3', 'head 4'], hl:[[1, 2], [1, 3]]});
t(180, 266, 'average over all 40 people', {size:13.5, c:'soft'});
```
Now it must choose between He and She. Two other heads take over, and they look at almost nothing but the name.
:::

## Why one look is not enough

To go on after "She", a model needs to know several things at once: who she is, what happened last, whether a sentence has ended. One softmax has one set of shares. If it spends 0.9 on the name, only 0.1 is left for everything else.

The answer is to have several sets of shares side by side. Each one is a **head**, with its own part of W_q, W_k and W_v. This is called **multi-head attention**.

The work hardly grows, because the heads share the width. Minnow has 64 numbers per token and 4 heads, so each head works with 64 / 4 = 16 numbers.

## Cut, look, join

Here is block 1 of Minnow with the heads written out one at a time. The result is compared with the real layer.

```python run hl=14-20
from minnow import load, tokenizer, rotate
import torch

m, tok = load(), tokenizer()
ids = tok.encode("Ravi gave Asha some").ids
layer, norm = m.model.layers[0].self_attn, m.model.layers[0].input_layernorm
x = norm(m.model.embed_tokens(torch.tensor([ids])))[0]
T = len(ids)
future = torch.ones(T, T, dtype=torch.bool).triu(1)

q = layer.q_proj(x).view(T, 4, 16)          # 4 heads of 16 numbers
k = layer.k_proj(x).view(T, 2, 16)          # heads 1+2 and 3+4 share
v = layer.v_proj(x).view(T, 2, 16)
found = []
for h in range(4):
    Q, K, V = rotate(q[:, h]), rotate(k[:, h // 2]), v[:, h // 2]
    s = (Q @ K.T / 16 ** 0.5).masked_fill(future, float("-inf"))
    found.append(s.softmax(-1) @ V)         # (tokens, 16)
joined = torch.cat(found, dim=-1)           # (tokens, 64)
out = layer.o_proj(joined)
print("one head:", tuple(found[0].shape), " joined:", tuple(joined.shape))
print("same as the layer:", torch.allclose(out, layer(x[None])[0], atol=1e-5))
```

Two lines are new. `rotate` brings in the position of each token ([two lessons ahead](@positions) you see how). And the keys and values are shared by pairs of heads, which saves memory ([Fewer notes, same questions](@shared-heads)).

At the end, `o_proj` mixes the four results. Before it, each head's 16 numbers lie next to each other and know nothing of the rest. After it, the 64 numbers can combine what several heads found.

::: hand Follow the shapes
A model has 12 tokens in the text, 64 numbers per token and 4 heads. Write the shape of the queries before the cut, after the cut, and the shape of all shares together.
---
Before: 12 x 64. After: 12 x 4 x 16, the same 768 numbers in groups. The shares: 4 x 12 x 12, one square for each head, 576 numbers.
:::

## Different heads, different jobs

Nobody gives a head its job. Do they really differ? Take all 40 people of Neelpur and measure two moments: the token after which a **food** must come, and the full stop after which **He** or **She** must come.

```python run
from minnow import load, tokenizer
from corpus import PEOPLE
import torch

m, tok = load(), tokenizer()
food, person = torch.zeros(4, 4), torch.zeros(4, 4)
with torch.no_grad():
    for name in PEOPLE:
        n = len(tok.encode(" " + name).ids)
        keep = []
        m(torch.tensor([tok.encode(f"Someone gave {name} some").ids]), keep=keep)
        food += torch.stack([a[0, :, -1, -1 - n:-1].sum(-1) for a in keep])
        n, keep = len(tok.encode(name).ids), []
        m(torch.tensor([tok.encode(f"{name} went to the hill.").ids]), keep=keep)
        person += torch.stack([a[0, :, -1, :n].sum(-1) for a in keep])
print("share on the name, before a food:\n", (food / 40).round(decimals=2))
print("share on the name, before He/She:\n", (person / 40).round(decimals=2))
```

Each table has one row for a block and one column for a head. Before a food, heads in blocks 2, 3 and 4 look at the name, five of them with a share of about 0.8 or more. Before He or She, the work falls to block 2: heads 3 and 4 give the name 0.99 and 0.98, and no other head gives it more than 0.3. The same model, the same name, other heads.

::: trap "Head 3 is the grammar head"
A name for a head is a summary of a few tests, not a fact about the model. Most heads do several things, and several heads do the same thing. If you switch one off, others often cover for it. You will measure that in [Open the box](@look-inside).
:::

::: exercise How many weights does the cut cost?
Compare the four tables of one attention layer with 1 head of 64 numbers and with 4 heads of 16, both without sharing. Which has more weights?
---
Neither. In both cases W_q, W_k, W_v and the output table are 64 x 64, together 16,384 weights. Only the way the numbers are grouped differs.

```python run
import torch.nn as nn

for heads, size in ((1, 64), (4, 16)):
    tables = [nn.Linear(64, heads * size, bias=False) for _ in range(3)]
    tables.append(nn.Linear(heads * size, 64, bias=False))
    print(heads, "x", size, "=", sum(t.weight.numel() for t in tables))
```
:::

::: quiz Why does a layer have an output table (o_proj) after the heads?
- [ ] To make the shares add up to 1
- [x] To let the results of the separate heads mix
- [ ] To hide the future
---
The softmax makes the shares, and the mask hides the future. After joining, the first 16 numbers come from head 1 only. The output table is the first place where the findings of two heads meet.
:::

::: recap
- A head is one set of queries, keys and values with its own shares.
- Heads split the width, so more heads don't mean more weights.
- The results are joined, then mixed by one more table.
- Heads specialise during training, but only roughly.
:::
