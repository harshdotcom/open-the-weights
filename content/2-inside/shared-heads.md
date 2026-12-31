---
title: Fewer notes, same questions
lead: "While a model writes, the keys and values of the whole text sit in memory. Letting several heads share them makes that memory 4, 8 or 70 times smaller."
docs: "GQA: Training Generalized Multi-Query Transformer Models | https://arxiv.org/abs/2305.13245; DeepSeek-V2 | https://arxiv.org/abs/2405.04434"
---
::: strip
```fig h=280 alt="Three ways to connect four query heads with keys and values: one set for each head, one set for two heads, one set for all."
[['own set for each head', 4, 'multi-head'], ['two share one', 2, 'grouped, as in Minnow'], ['all share one', 1, 'multi-query']].forEach(([l, n, s], r) => { const y = 34 + r * 88;
  range(4).forEach(i => { const kv = Math.floor(i * n / 4), x2 = 40 + (kv + .5) * 160 / n - 20; line(40 + i * 40, y, x2 + 20 - 20 + 0, y + 40, {c:'soft'}); });
  range(4).forEach(i => dot(40 + i * 40, y, 8, 'hot'));
  range(n).forEach(j => { const x = 40 + (j + .5) * 160 / n - 20; box(x - 13, y + 40, 26, 16, '', {fill:'neg'}); });
  t(204, y + 18, l, {a:'start', size:14.5, b:true}); t(204, y + 38, s, {a:'start', size:13.5, c:'soft'}); });
```
Yellow: heads with their own query. Cold blocks: keys and values that must be kept. The questions stay, the notes shrink.

```fig h=280 alt="Memory for 40,960 tokens in Qwen3-8B: 24.2 GB without sharing, 6.0 GB with 8 shared sets, 0.8 GB with one."
t(180, 28, 'notes for 40,960 tokens', {b:true}); t(180, 50, 'in a model like Qwen3-8B', {size:14, c:'soft'});
bars(14, 76, [['32 sets', 24.2, 'soft'], ['8 sets', 6.0, 'neg'], ['1 set', .8, 'soft']], {w:180, lw:76, rh:50, fmt:v => v.toFixed(1) + ' GB'});
t(180, 258, 'the real one keeps 8 sets for 32 heads', {size:14, c:'soft'});
```
The weights of this model take 16.4 GB. Without sharing, the notes for one long text would be larger than the model.

```fig h=280 alt="Two squares drawn to scale: 40,960 numbers for all heads of one block, and the 576 numbers that DeepSeek-V3 keeps instead."
box(24, 40, 202, 202, '40,960', {fill:'card', mono:true, size:20, sub:'numbers per token'}); box(272, 218, 24, 24, '', {fill:'neg'}); t(284, 206, '576', {mono:true, size:20, c:'neg'});
t(125, 266, 'full keys and values', {size:14, c:'soft'}); t(284, 266, 'what it keeps', {size:14, c:'soft'}); t(180, 24, 'one block of DeepSeek-V3', {b:true});
```
A third way: keep one short summary and rebuild all keys and values from it. Both squares are to scale.
:::

## The notes are the problem

While a model writes, each new token looks back at all earlier ones. It needs their keys and values, so these are kept in memory: the [KV cache](@kv-cache). For every token of the text and every block, that is one key and one value per head.

The queries are not kept. A token asks once, and then never again.

So the memory depends on the number of **key and value heads**, not on the number of query heads. This is where one can save.

## Share the notes

In **grouped-query attention** (GQA), a few query heads read the same set of keys and values. Each head still asks its own question and gets its own shares. In **multi-query attention** all heads share one set.

Minnow has 4 query heads and 2 sets. See what its file holds, and what one token costs.

```python run
from minnow import load, tokenizer
import torch

m, tok = load(), tokenizer()
layer = m.model.layers[0].self_attn
for name in ("q_proj", "k_proj", "v_proj"):
    print(name, tuple(getattr(layer, name).weight.shape))

ids = tok.encode("Kabir has a green parrot. The").ids
cache = m.empty_cache()
m(torch.tensor([ids]), cache)
print("kept in one block:", tuple(cache[0][0].shape), "keys,",
      tuple(cache[0][1].shape), "values")

keep = []
m(torch.tensor([ids]), keep=keep)
first = keep[0][0, :2, -1, :5]               # heads 1 and 2 share a set
print("shares of head 1:", [round(s, 2) for s in first[0].tolist()])
print("shares of head 2:", [round(s, 2) for s in first[1].tolist()])
```

The key table makes 32 numbers instead of 64. Two sets of 16 are kept for each token instead of four. Heads 1 and 2 read the same notes and still look at different places, because their queries differ.

Does the answer get worse? The GQA paper reports a quality close to separate heads, at a speed close to a single set. That is why the middle way is common today: of ten models whose settings we compared for this course, seven share like this. The other three use the trick at the end of this lesson.

## What it saves in a real model

The sum is short: blocks x 2 (a key and a value) x sets x numbers per head x bytes per number. The settings below come from the config files of the models.

```python run
def per_token(blocks, sets, size, bytes=2):
    return blocks * 2 * sets * size * bytes

for sets in (32, 8, 1):                       # Qwen3-8B really has 8
    b = per_token(36, sets, 128)
    print(f"{sets:2} sets: {b / 1e3:5.0f} kB per token, "
          f"{b * 40960 / 1e9:4.1f} GB for 40,960 tokens")
```

40,960 is the longest text in the settings of Qwen3-8B. And this is for **one** person. A server with 50 people at once keeps 50 such caches. You do the full sum in [How large the cache gets](@cache-size).

## Keep a summary instead

DeepSeek found another way, called **multi-head latent attention** (MLA). The model squeezes each token into one short list, and builds the keys and values of all heads from it when it needs them.

DeepSeek-V3 has 128 heads. Its settings say that the short list has 512 numbers (`kv_lora_rank`), plus 64 numbers for the position (`qk_rope_head_dim`). The code in the transformers library stores exactly these two.

```python run
heads, key, value = 128, 128 + 64, 128
full = heads * (key + value)
short = 512 + 64
print(f"{full:,} numbers in full, {short} kept: {full / short:.0f} times less")
```

The price is extra multiplications for each new token, because the keys and values must be rebuilt. MLA pays with calculation to save memory. The DeepSeek-V2 paper reports a cache 93.3% smaller than that of the maker's earlier 67B model.

::: trap Changing num_key_value_heads yourself
The settings describe the tables in the file. If you write another number of sets, the tables no longer fit and loading fails. To change the sharing one has to change the weights and train again. The GQA paper did that with about 5% of the original training compute.
:::

::: exercise A big model with small notes
gpt-oss-120b has 36 blocks, 64 heads, 8 sets, and 64 numbers per head. Qwen3-8B has 36 blocks, 32 heads, 8 sets, and 128 numbers per head. Which one needs more cache per token?
---
```python run
for name, blocks, sets, size in (("gpt-oss-120b", 36, 8, 64),
                                 ("Qwen3-8B", 36, 8, 128)):
    print(f"{name:13} {blocks * 2 * sets * size * 2 / 1e3:.0f} kB per token")
```
The small model needs twice as much. (Both sums use 2 bytes per number.) The size of the cache has little to do with the size of the model. Always look at the settings.
:::

::: quiz In grouped-query attention, what do the heads of one group have in common?
- [ ] The same query, so they look at the same places
- [x] The same keys and values, but each asks with its own query
- [ ] The same output
---
If the queries were the same too, the heads would be copies and one would be enough. Different questions to the same notes give different answers.
:::

::: recap
- Keys and values are kept for every token of a text. Queries are not.
- Grouped heads share keys and values. Minnow: 4 heads, 2 sets. Qwen3-8B: 32 heads, 8 sets.
- MLA keeps a short summary per token and rebuilds the rest.
- The number of sets is fixed in the weights. You choose it by choosing the model.
:::
