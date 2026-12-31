---
title: Ask, offer, hand over
lead: "One look back is a handful of small multiplications, one softmax and one sum. You do all of it with a pencil, then PyTorch gives the same numbers."
docs: Attention Is All You Need | https://arxiv.org/abs/1706.03762
---
::: strip
```fig h=260 alt="Each token's row of numbers is turned into three shorter lists: a query, a key and a value."
t(66, 30, 'one token', {size:14, c:'soft'}); vec(52, 42, [2, 0, 1, -1, 0, 1], {v:true, cell:28});
const q = vec(214, 48, [2, -1, 0], {cell:34, ch:26}), k = vec(214, 126, [1, 2, -1], {cell:34, ch:26}), v = vec(214, 206, [-1, 1, 2], {cell:34, ch:26});
arrow([88, 100], [206, 61], {}); arrow([88, 126], [206, 139], {}); arrow([88, 152], [206, 219], {});
t(265, 38, 'query', {b:true, c:'hot'}); t(265, 116, 'key', {b:true}); t(265, 196, 'value', {b:true, c:'neg'});
t(265, 90, 'what do I look for?', {size:13, c:'soft'}); t(265, 168, 'what can I be found by?', {size:13, c:'soft'}); t(265, 248, 'what do I hand over?', {size:13, c:'soft'});
```
Three tables of weights turn each token into three short lists. Each list has one job.

```fig h=260 alt="The query of some is compared with three keys. The scores 4, 2 and 0 become shares 0.768, 0.187 and 0.045."
t(74, 26, 'query of "some"', {size:14, c:'hot'}); vec(44, 36, [2, 0], {cell:30, show:0, max:2});
const n = ['Asha', 'gave', 'some'], K = [[2, 0], [1, 1], [0, 2]], S = [4, 2, 0], W = [.768, .187, .045];
t(170, 98, 'key', {size:14, c:'soft'}); t(240, 98, 'score', {size:14, c:'soft'}); t(314, 98, 'share', {size:14, c:'soft'});
n.forEach((s, i) => { const y = 110 + i * 48; t(120, y + 20, s, {a:'end', mono:true, size:15}); vec(140, y, K[i], {cell:30, show:0, max:2}); t(240, y + 20, String(S[i]), {mono:true, size:17, b:true});
  heat(W[i], 1, 280, y, 68, 30, 4); t(314, y + 20, W[i].toFixed(3), {mono:true, size:15, c:W[i] > .5 ? 'on' : 'ink'}); });
```
A query meets every key. The better they agree, the higher the score, and a softmax turns scores into shares.
:::

## Why three lists, not one

A token can need one thing and offer another. "some" **needs** a name. "Asha" **is** a name. If each token had only one list, tokens would find those that are like themselves, and "some" would find "some".

So the model learns three tables of weights, called W_q, W_k and W_v:

- the **query** says what this token is looking for,
- the **key** says what it can be found by,
- the **value** is what it hands over when it is found.

Agreement of a query and a key is measured with the [dot product](@vectors): multiply pair by pair, add up.

## The whole sum with a pencil

Our sentence ends with three tokens: Asha, gave, some. Each has two numbers. Read the first as "I am a name" and the second as "I need a name".

::: hand What does "some" take?
Rows of the tokens: Asha [2, 0], gave [1, 1], some [0, 2].

W_q swaps the two numbers. W_k leaves them. W_v multiplies the first by 3 and leaves the second. Work out what "some" gets.
---
**1. Lists.** The query of "some" is [2, 0]. The keys are [2, 0], [1, 1], [0, 2]. The values are [6, 0], [3, 1], [0, 2].

**2. Scores.** Query times each key: 2x2 + 0x0 = **4**, then 2x1 + 0x1 = **2**, then 2x0 + 0x2 = **0**.

**3. Divide** by the root of the list length, root 2 = 1.414: 2.83, 1.41, 0.

**4. Softmax.** e to these powers: 16.92, 4.11, 1. Their sum is 22.03. Shares: **0.768, 0.187, 0.045**.

**5. Mix the values.** First number: 0.768x6 + 0.187x3 + 0.045x0 = **5.17**. Second: 0.768x0 + 0.187x1 + 0.045x2 = **0.28**.

"some" came with [0, 2], a need. It leaves with [5.17, 0.28], mostly Asha.
:::

Now the same in code, for all three tokens at once. This is the famous line of the paper.

```python run type hl=8-10
import torch

x = torch.tensor([[2., 0.], [1., 1.], [0., 2.]])    # Asha, gave, some
W_q = torch.tensor([[0., 1.], [1., 0.]])
W_k = torch.tensor([[1., 0.], [0., 1.]])
W_v = torch.tensor([[3., 0.], [0., 1.]])

Q, K, V = x @ W_q, x @ W_k, x @ W_v
shares = (Q @ K.T / 2 ** 0.5).softmax(-1)
out = shares @ V

print("scores of 'some':", (Q @ K.T)[2].tolist())
print("shares:", [round(s, 3) for s in shares[2].tolist()])
print("result:", [round(v, 2) for v in out[2].tolist()])
ready = torch.nn.functional.scaled_dot_product_attention(Q, K, V)
print("PyTorch's own:", [round(v, 2) for v in ready[2].tolist()])
```

`Q @ K.T` holds every query against every key: 3 tokens, 3 x 3 scores. With 1,000 tokens it holds a million. Remember that square. It is the cost of attention.

::: idea Three lines
Attention is: scores = Q times K, shares = softmax of the scores, result = shares times V. Every model in this course uses it, or a cheaper stand-in for it.
:::

## Why divide by the root

Longer lists give larger dot products, only because more numbers are added. Large scores make a softmax pick one winner and ignore the rest.

```python run
import torch

torch.manual_seed(0)
for d in (2, 16, 128, 1024):
    q, k = torch.randn(2000, 1, d), torch.randn(2000, 8, d)
    score = (q * k).sum(-1)                     # 8 keys for each query
    raw = score.softmax(-1).amax(-1).mean()
    cut = (score / d ** 0.5).softmax(-1).amax(-1).mean()
    print(f"d={d:5}  size {score.std():5.1f}  "
          f"top share {raw:.2f}, divided {cut:.2f}")
```

These are random lists, so no key deserves to win. The typical score grows like the root of d: about 4 for 16 numbers, about 32 for 1,024. Without the division one key gets nearly everything by luck. With it, the top share stays about the same for every d. A new model can then start with an open mind.

::: trap Mixing up keys and values
Shares come from queries and keys. The result is made of values only. In the pencil sum, "Asha" was found because its key began with 2, but what arrived was its value, 6. If a head finds the right token and still helps nobody, its value table is the place to look.
:::

::: exercise What does "gave" take?
Do the five steps for the token "gave". Its query is [1, 1]. Before you calculate: which token will it prefer?
---
None. The scores are 1x2 + 1x0 = 2, 1x1 + 1x1 = 2 and 1x0 + 1x2 = 2. Equal scores give equal shares of one third, whatever you divide by. The result is the plain average of the values: [(6 + 3 + 0) / 3, (0 + 1 + 2) / 3] = [3, 1].

```python run
import torch

Q = torch.tensor([1., 1.])
K = torch.tensor([[2., 0.], [1., 1.], [0., 2.]])
V = torch.tensor([[6., 0.], [3., 1.], [0., 2.]])
print(((K @ Q) / 2 ** 0.5).softmax(-1) @ V)
```
:::

::: quiz A text gets twice as long. How many scores does one head calculate now?
- [ ] Twice as many
- [x] Four times as many
- [ ] The same number, only larger
---
Every query meets every key, so the scores fill a square. Double both sides and the area is four times as large. In the [next lesson](@causal-mask) half of the square is thrown away, but it still grows like a square.
:::

::: recap
- Query: what I look for. Key: what I am found by. Value: what I hand over.
- Score = dot product of a query and a key, divided by the root of their length.
- Softmax makes shares, and the shares mix the values.
- All scores of a text form a square, so work grows with the square of the length.
:::
