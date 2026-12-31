---
title: Never read a word twice
lead: "Without a cache, a model reads the whole text again for every new token. Keep two small lists for each token, and it reads each one only once."
docs: Fast Transformer Decoding (multi-query attention) | https://arxiv.org/abs/1911.02150
---
::: strip
```fig h=240 alt="Without a cache every new token makes the model read all earlier tokens again, a growing triangle of work."
t(180, 24, 'read everything again', {b:true});
for (let i = 0; i < 7; i++) for (let j = 0; j <= i; j++) heat(j === i ? 1 : .55, 1, 74 + j * 30, 40 + i * 25, 30, 25);
t(64, 58, 'token 1', {a:'end', size:13, c:'soft'}); t(64, 208, 'token 7', {a:'end', size:13, c:'soft'}); t(180, 232, '28 reads for 7 tokens', {size:14, c:'pos'});
```
Each row is one new token. Each square is one token that must be read. The work grows like a triangle.

```fig h=240 alt="With a cache only the newest token is read; the others are taken from memory."
t(180, 24, 'keep what you know', {b:true});
for (let i = 0; i < 7; i++) for (let j = 0; j <= i; j++) heat(j === i ? 1 : -.3, 1, 74 + j * 30, 40 + i * 25, 30, 25);
t(64, 58, 'token 1', {a:'end', size:13, c:'soft'}); t(64, 208, 'token 7', {a:'end', size:13, c:'soft'}); t(180, 232, '7 reads, the rest from memory', {size:14, c:'neg'});
```
With a cache only the warm squares are read. The cold ones wait in memory.
:::

## Why the old tokens can be kept

In [attention](@queries-keys), each token makes three lists of numbers: a query, a key and a value. A new token compares **its own query** with the **keys** of all tokens before it, then collects their **values**.

An earlier token never looks at a later one. So its key and its value do not change when the text grows. The model can compute them once and keep them. This store is the **KV cache**.

The query is not kept. Only the newest token asks a question.

```python run hl=9-12
import time, torch
from minnow import load, tokenizer

m, tok = load(), tokenizer()
ids = tok.encode("One morning, Asha").ids

plain = list(ids)
with torch.no_grad():
    for _ in range(40):                       # reads the whole text each time
        plain.append(int(m(torch.tensor([plain]))[0, -1].argmax()))
    cache, new, kept = m.empty_cache(), ids, list(ids)
    for _ in range(40):                       # reads only what is new
        t = int(m(torch.tensor([new]), cache)[0, -1].argmax())
        kept.append(t); new = [t]
print("same text:", plain == kept)
print("in the cache of block 1:", tuple(cache[0][0].shape))
```

The two ways give exactly the same tokens. A KV cache is not an approximation. The shape says: 1 text, 2 sets of keys (Minnow [shares them between heads](@shared-heads)), one row for every token read so far, 16 numbers in each.

## What it saves

Count the tokens that have to be read for a prompt of 1,000 tokens and an answer of 500.

```python run
prompt, answer = 1000, 500
again = sum(prompt + i for i in range(answer))
once = prompt + answer - 1
print(f"without a cache {again:,} reads, with a cache {once:,}")
print(f"{again / once:.0f} times fewer reads")
```

::: idea Memory for speed
The KV cache turns work into memory. From here on, the question for a server is no longer "how fast can it calculate" but "how many caches fit on the GPU". You work that out in [How large the cache gets](@cache-size).
:::

::: trap One cache for two people
The cache belongs to one text. If a server mixes up two caches, one person gets an answer to the question of someone else. When you write your own engine, a cache always travels with its request.
:::

::: exercise Go back three tokens
You let the model write 20 tokens, then you want to undo the last 3 and continue differently. What must happen to the cache?
---
Cut the last three rows from every key and value table. The rows before them stay right, because no earlier token ever looked at the three you removed.

```python run
import torch
from minnow import load, tokenizer

m, tok = load(), tokenizer()
ids = tok.encode("One morning, Asha went to the river.").ids
with torch.no_grad():
    cache = m.empty_cache()
    m(torch.tensor([ids]), cache)
    for c in cache:
        c[0], c[1] = c[0][:, :, :-3], c[1][:, :, :-3]
    short = m(torch.tensor([ids[-3:]]), cache)[0, -1]
    whole = m(torch.tensor([ids]))[0, -1]
print("largest difference:", f"{(short - whole).abs().max().item():.6f}")
```
The tiny difference that is left is rounding.
:::

::: quiz What does the cache hold for each token that was read?
- [ ] Its query, because the next token needs it
- [x] Its key and its value, in every block
- [ ] Its probability
---
A new token brings its own query. From the older tokens it needs the keys, to compare, and the values, to collect. Every block has its own attention, so every block has its own cache.
:::

::: recap
- Keys and values of old tokens never change, so they are computed once and kept.
- The answer is exactly the same as without the cache.
- The reads fall from a triangle to a line, and memory becomes the thing you run out of.
:::
