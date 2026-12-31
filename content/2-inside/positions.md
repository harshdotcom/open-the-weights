---
title: Turn, don't count
lead: "Attention sees a bag of words without order. A small turn, different for each position, puts the order back. You check it with a clock and with Minnow."
docs: RoFormer (rotary position embedding) | https://arxiv.org/abs/2104.09864
---
::: strip
```fig h=260 alt="Two clocks. In the first the hands are for positions 1 and 3, in the second for positions 5 and 7. The hands stand elsewhere, but the angle between them is the same."
const hand = (cx, cy, p, c, s) => { const g = -p * Math.PI / 5; arrow([cx, cy], [cx + 58 * Math.cos(g), cy + 58 * Math.sin(g)], {c, sw:3}); t(cx + 76 * Math.cos(g), cy + 76 * Math.sin(g) + 5, s, {c, mono:true, size:15}); };
for (const [cx, a, b, l] of [[95, 1, 3, 'positions 1 and 3'], [265, 5, 7, 'positions 5 and 7']]) { ring(cx, 118, 62, {c:'line'}); hand(cx, 118, a, 'hot', String(a)); hand(cx, 118, b, 'pos', String(b)); t(cx, 222, l, {size:14}); }
t(180, 248, 'both pairs: the same angle in between', {size:14, c:'soft'});
```
Each position turns the hand a bit further. Two tokens that are two apart always have the same angle between them.

```fig h=260 alt="Three rows of small clocks for positions 0 to 5. The hand of the first pair moves fast, that of the third slowly, that of the fifth hardly at all."
range(6).forEach(p => t(104 + p * 45, 28, String(p), {mono:true, size:14, c:'soft'}));
[[1, 'pair 1', '6 tokens'], [.1, 'pair 3', '63 tokens'], [.01, 'pair 5', '628 tokens']].forEach(([s, n, turn], r) => { const y = 66 + r * 72; t(66, y - 4, n, {a:'end', size:14}); t(8, y + 14, turn, {a:'start', size:13, c:'soft'});
  range(6).forEach(p => { const x = 104 + p * 45 , g = -p * s; ring(x, y, 17, {c:'line'}); line(x, y, x + 16 * Math.cos(g), y + 16 * Math.sin(g), {c:r === 0 ? 'pos' : r === 1 ? 'hot' : 'neg', sw:3}); }); });
```
Minnow turns eight pairs at eight speeds. Below each pair stands how many tokens one full turn takes. Fast hands tell neighbours apart, slow ones tell near from far.
:::

## A bag of words

Look at the sum again: scores are dot products, and the result is a sum over tokens. Nothing in it says who came first. Shuffle the earlier tokens and the last one finds exactly the same.

```python run
import torch

torch.manual_seed(0)
q, k, v = torch.randn(1, 16), torch.randn(4, 16), torch.randn(4, 16)
look = lambda q, k, v: (q @ k.T / 4).softmax(-1) @ v

mixed = [2, 0, 3, 1]                         # the same tokens, other order
print("in order:", look(q, k, v)[0, :3])
print("shuffled:", look(q, k[mixed], v[mixed])[0, :3])
```

For a language model this is a disaster. "Asha gave Ravi some" and "Ravi gave Asha some" hold the same words, and the food must be another one.

## Turn each pair by its position

The most used cure is called **RoPE** (rotary position embedding). Take the query and the key as pairs of numbers. A pair is a point on a map, or the hand of a clock. Turn it by an angle that grows with the position. Then calculate the score as before.

Why does this give the order? A dot product of two hands depends on the angle **between** them. If one hand is turned 7 steps and the other 5, only the 2 steps of difference remain.

::: hand Four steps to a full turn
Turn 90 degrees to the left for each position. The query and the key are both [1, 0]. What is the score when they stand at positions 3 and 1? And at positions 10 and 8?
---
A turn of 90 degrees makes [1, 0] into [0, 1], then [-1, 0], then [0, -1], then [1, 0] again.

Positions 3 and 1: the query is [0, -1], the key [0, 1]. Score: 0x0 + (-1)x1 = **-1**.

Positions 10 and 8: 10 steps are two full turns and 2 steps, so the query is [-1, 0]. 8 steps are two full turns, so the key is [1, 0]. Score: **-1** again. The gap is 2 both times.
:::

This is the function that Minnow uses. It is seven lines long, and it has no weights to learn.

```python run type hl=5-7
import torch

def rotate(x, start=0, theta=10000.0):
    T, d = x.shape[-2], x.shape[-1]
    speed = theta ** (-torch.arange(0, d, 2) / d)        # one per pair
    angle = torch.arange(start, start + T)[:, None] * speed
    cos, sin = angle.cos().repeat(1, 2), angle.sin().repeat(1, 2)
    a, b = x.chunk(2, dim=-1)
    return x * cos + torch.cat([-b, a], dim=-1) * sin

torch.manual_seed(0)
q, k = torch.randn(1, 16), torch.randn(1, 16)
for i, j in [(5, 2), (23, 20), (73, 70), (12, 2)]:
    s = (rotate(q, i) @ rotate(k, j).T).item()
    print(f"query at {i:2}, key at {j:2}: score {s:.4f}")
```

The first three have the same gap of 3 and the same score. The last has a gap of 10, and another score. A head can now learn things like "the token right before me", and it works anywhere in the text.

Two things are easy to miss. Only queries and keys are turned. The values stay as they are, because their content must not depend on the place. And nothing is added to the token's own numbers. (The 2017 paper did add a position pattern to them.)

## Take the turning away

What does Minnow do if we switch it off?

::: predict Without positions, which food comes after "Asha gave Ravi some"?
```python run
import minnow, torch

m, tok = minnow.load(), minnow.tokenizer()

def best(text):
    c = m(torch.tensor([tok.encode(text).ids]))[0, -1].softmax(-1)
    return f"{tok.decode([int(c.argmax())])!r} {c.max():.2f}"

texts = ["Asha gave Ravi some", "Ravi gave Asha some"]
print("with positions:   ", [best(t) for t in texts])
minnow.rotate = lambda x, *rest: x            # no turning any more
print("without positions:", [best(t) for t in texts])
```
---
Both guesses are wrong, and Minnow is still sure of itself. Ravi eats rice and Asha mangoes, but it says bread for one and "n", the start of nuts, for the other. The weights were trained with turned queries and keys, and without them the heads fetch the wrong things.

Why are the two guesses not equal, if the order is gone? The two texts are not quite the same bag of tokens: a name at the start has no space before it, so it is [cut differently](@token-traps). And the [mask](@causal-mask) lets a little order through, because each token has seen only what came before it.
:::

## Longer than it ever practised

A rule that works at any place should also work far out, or not? Minnow was trained on pieces of 96 tokens. Give it 384 tokens of stories in a row, and measure the average chance it gives to the right next token.

```python run
from minnow import load, tokenizer
from corpus import stories
import torch

m, tok = load(), tokenizer()
rows = []
for seed in range(12):
    ids = [t for s in stories(20, 500 + seed) for t in tok.encode(s).ids + [0]]
    rows.append(ids[:385])
x = torch.tensor(rows)
with torch.no_grad():
    chance = m(x[:, :-1]).softmax(-1)
right = chance.gather(-1, x[:, 1:, None])[..., 0].mean(0)
for a in range(0, 384, 64):
    print(f"tokens {a:3} to {a + 63:3}: {right[a:a + 64].mean():.2f}")
```

Up to about the trained length all is well. After that it falls quickly, to about half. The turn is defined for every position, but the heads have never seen such large gaps.

::: trap "I'll set the maximum length to a million"
The number `max_position_embeddings` in a model's settings states what the makers prepared it for. Writing a larger number there doesn't teach the model anything. Makers reach long texts by training on long texts, often after changing the speeds (a larger `rope_theta`, or a stretching method called YaRN). You will find these keys in [Read a config file](@read-config).
:::

::: exercise How slow is the slowest hand?
Minnow has 16 numbers per head, so 8 pairs. The speed of pair i, counted from 0, is 10000 to the power of -i/8 (in radians per token). How many tokens does a full turn take for the first and for the last pair?
---
```python run
import math

for i in (0, 7):
    speed = 10000 ** (-i / 8)
    print(f"pair {i + 1}: {2 * math.pi / speed:,.0f} tokens for a full turn")
```
Within the 96 tokens of its training, the slowest hand moves less than 2 degrees. It carries almost no information in such a small model. In a model for a million tokens the slow hands matter much more.
:::

::: quiz Why does RoPE turn the queries and keys instead of adding the position to the score?
- [ ] Because turning makes the numbers larger
- [x] Because after turning, the positions enter the score only as the distance between two tokens
- [ ] Because values need a position too
---
Turning doesn't change the length of a hand. The score then depends on what the two tokens are and how far apart they stand, wherever in the text that is. Values are not turned at all.
:::

::: recap
- One plain look back doesn't know the order of the words.
- RoPE turns pairs of numbers in queries and keys by an angle that grows with the position.
- What counts for the score is the distance between two tokens, not where in the text they stand.
- Turning works at any position, but the model is only good at lengths it was trained for.
:::
