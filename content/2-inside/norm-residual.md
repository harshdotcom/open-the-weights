---
title: The road that is only added to
lead: "Each layer writes a small note onto a token and never erases it. You follow the road through Minnow, block by block, and see what happens when it is cut."
docs: "Deep Residual Learning | https://arxiv.org/abs/1512.03385; Root Mean Square Layer Normalization | https://arxiv.org/abs/1910.07467"
---
::: strip
```fig h=300 alt="A straight road from the token at the bottom to the scores at the top. Attention and the feed-forward layer stand beside it, read from the road and add their result to it."
line(110, 268, 110, 34, {c:'sand', sw:7}); arrow([110, 40], [110, 26], {c:'sand', head:14, sw:7});
t(110, 292, 'token', {c:'sand', size:14}); t(110, 16, 'scores', {c:'sand', size:14});
const A = (y, l) => { const n = box(150, y + 28, 56, 26, 'norm', {size:14}), b = box(222, y + 28, 124, 26, l, {fill:'neg', size:14}); arrow([113, y + 60], [150, y + 44], {bend:-.2}); line(206, y + 41, 222, y + 41, {c:'soft'}); arrow([284, y + 27], [120, y], {bend:.25, c:'pos'}); ring(110, y, 9, {fill:'pos', c:'n'}); t(110, y + 5, '+', {c:'on', b:true, size:17}); };
A(166, 'attention'); A(70, 'feed-forward');
```
One block. Both layers read from the road and add to it. Nothing on the road is ever replaced.

```fig h=300 alt="Typical size of the numbers on the road of Minnow: 0.2 at the start, then 0.7, 1.3, 2.2 and 7.3 after the four blocks."
t(180, 26, 'size of the numbers on the road', {b:true});
bars(14, 50, [['embedding', .203, 'neg'], ['after block 1', .691, 'pos'], ['after block 2', 1.325, 'pos'], ['after block 3', 2.208, 'pos'], ['after block 4', 7.26, 'pos']], {w:170, lw:112, rh:44, fmt:v => v.toFixed(1)});
t(180, 288, 'measured in Minnow on one story', {size:13.5, c:'soft'});
```
Each block adds its part, so the numbers grow. That is why every layer first brings them back to a normal size.
:::

## Add, don't replace

A block could take a token's row, work on it and pass on the result. Instead it passes on **the row plus the result**:

    x = x + attention(norm(x))
    x = x + feed_forward(norm(x))

The road from the first line to the last is called the **residual stream**. Each layer reads the whole of it and writes a correction. The token's own row is still in there at the end, below everything that was added.

What does this buy? Send two different tokens through 60 random layers and ask how much of the start is left. A likeness of 1 means the same direction, 0 means nothing in common.

```python run
import torch
import torch.nn.functional as F

torch.manual_seed(0)
d, start = 1024, torch.randn(1024)
layers = [torch.randn(d, d) / d ** 0.5 for _ in range(60)]
unit = lambda x: x / x.pow(2).mean().sqrt()

for add in (False, True):
    x, left = start, []
    for i, W in enumerate(layers):
        out = torch.tanh(W @ unit(x))
        x = x + out if add else out
        if i + 1 in (1, 5, 20, 60):
            left.append(round(F.cosine_similarity(x, start, 0).item(), 2))
    print("with the road:   " if add else "without the road:", left)
```

Without the road, the start can't be recognised after a single layer. With it, some of the start still shows after 60. During training the same road works in the other direction: corrections can travel from the end back to the first layer without passing through every table. Before this idea, very deep networks were hard to train. The paper that brought it (for images) went to 152 layers.

## Bring it back to a normal size

Adding has a cost: the numbers grow. A layer that gets numbers of size 0.2 today and 7 tomorrow can't work well. So each layer first **normalises** what it reads.

**RMSNorm** divides a row by its typical size. RMS stands for root mean square: square all numbers, take the mean, take the root.

::: hand Normalise four numbers
A token has the row [2, 4, 4, 8]. What does RMSNorm make of it? And of [20, 40, 40, 80]?
---
Squares: 4, 16, 16, 64. Their sum is 100, the mean 25, the root **5**. Divide: **[0.4, 0.8, 0.8, 1.6]**.

The second row has the root 50, and gives the same [0.4, 0.8, 0.8, 1.6]. Only the pattern counts, not how loud it is.
:::

After the division, each of the 64 columns is multiplied by one learned weight. That is all: 64 weights for one norm, 576 in the whole of Minnow.

```python run
import torch
from minnow import load

x = torch.tensor([2., 4., 4., 8.])
print("by hand:", (x / x.pow(2).mean().sqrt()).round(decimals=2))

norm = load().model.norm
row = torch.randn(64, generator=torch.Generator().manual_seed(0))
gap = (norm(row) - norm(row * 100)).abs().max().item()
print("same answer for a row 100 times as large:", gap < 1e-3)
print("first learned weights:", [round(v, 2) for v in norm.weight[:5].tolist()])
```

Note where the norm stands: on the side road, not on the main one. The road itself is not divided until the very end, by one last norm before the scores.

## Follow one story through Minnow

```python run hl=11-14
from minnow import load, tokenizer
from corpus import stories
import torch

m, tok = load(), tokenizer()
size = lambda x: x.pow(2).mean(-1).sqrt().mean().item()
ids = [0] + tok.encode(stories(1, 99)[0]).ids
with torch.no_grad():
    x = m.model.embed_tokens(torch.tensor([ids]))
    print(f"start: {size(x):.2f}")
    for i, block in enumerate(m.model.layers):
        a = block.self_attn(block.input_layernorm(x))
        x = x + a
        f = block.mlp(block.post_attention_layernorm(x))
        x = x + f
        print(f"block {i + 1}: attention adds {size(a):.2f}, "
              f"feed-forward adds {size(f):.2f}, road {size(x):.2f}")
```

Two things to see. The feed-forward layer writes more than the attention in every block. And the last block writes by far the most: it turns what was found into scores for the next token.

::: predict Same weights, no road: each layer replaces the row. How good is Minnow then?
```python run
from minnow import load, tokenizer
from corpus import stories
import torch

m, tok = load(), tokenizer()

@torch.no_grad()
def chance(keep, texts=stories(40, 99)):
    total = n = 0
    for s in texts:
        ids = torch.tensor([[0] + tok.encode(s).ids])
        x = m.model.embed_tokens(ids)
        for b in m.model.layers:
            x = keep * x + b.self_attn(b.input_layernorm(x))
            x = keep * x + b.mlp(b.post_attention_layernorm(x))
        p = (m.model.norm(x) @ m.model.embed_tokens.weight.T).softmax(-1)
        total += p[0, :-1].gather(-1, ids[0, 1:, None]).sum().item()
        n += ids.shape[1] - 1
    return total / n

print(f"with the road: {chance(1):.2f}   without: {chance(0):.4f}")
```
---
Almost useless: 0.01 instead of 0.86. A blind guess among 512 tokens would get 0.002. Each layer of Minnow has learned to write a **correction**. Taken alone, a correction is no replacement for the row it was meant to correct.
:::

::: trap Forgetting the last norm
After the last block there is one more norm, before the scores. If you write your own model and leave it out, it still runs. But the numbers on the road are more than 4 times as large as after the norm, so all scores come out too large, and the model is far too sure of everything, also of its mistakes. When a rebuilt model gives strange text, compare it part by part with a working one, as in the [next lesson](@whole-model).
:::

::: quiz Why does a norm come before each layer?
- [ ] To make the shares add up to 1
- [ ] To erase what earlier layers wrote
- [x] So that a layer always gets numbers of the same size, however much was added
---
Making the shares add up to 1 is the job of the softmax. And nothing is erased: the norm works on a copy for the layer, and the road keeps everything.
:::

::: recap
- Every layer adds to a token's row. This road is the residual stream.
- The road keeps the start alive and makes deep networks trainable.
- RMSNorm divides by the typical size, then applies one learned weight per column.
- In Minnow the numbers grow from 0.2 to about 7 along the road.
:::
