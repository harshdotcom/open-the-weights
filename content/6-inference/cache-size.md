---
title: How large the cache gets
lead: "Four numbers from a model's config file tell you how much memory each word of a conversation costs. Then you know how many people fit on a GPU."
docs: DeepSeek-V2 (multi-head latent attention) | https://arxiv.org/abs/2405.04434; GQA | https://arxiv.org/abs/2305.13245; KIVI (2-bit cache) | https://arxiv.org/abs/2402.02750
---
::: strip
```fig h=250 alt="The size of the cache for one token: layers times two times shared heads times head size times bytes."
t(180, 26, 'one token of Qwen3-8B', {b:true});
[['36', 'layers', 'neg'], ['2', 'key and value', 'neg'], ['8', 'shared heads', 'neg'], ['128', 'numbers in each', 'neg'], ['2', 'bytes per number', 'neg']].forEach(([n, l], i) => { const y = 44 + i * 30; t(112, y + 19, n, {a:'end', mono:true, size:18, b:true, c:'neg'}); if (i) t(56, y + 19, '\u00d7', {c:'soft', size:17}); t(132, y + 19, l, {a:'start', c:'ink'}); });
line(40, 200, 320, 200, {c:'soft'}); t(180, 230, '= 147,456 bytes', {mono:true, size:18, b:true, c:'hot'});
```
Every token that was read leaves this much behind, for as long as the conversation lives.

```fig h=250 alt="A straight line: the cache of Qwen3-8B grows from zero to 6 gigabytes at 40,960 tokens."
plot(52, 40, 280, 150, [{p:[[0, 0], [40960, 6.04]], c:'neg'}], {xt:[[0, '0'], [20480, '20k'], [40960, '41k']], yt:[[0, '0'], [2, '2'], [4, '4'], [6, '6']], y1:6.5, xl:'tokens in one conversation', yl:'cache in GB'});
dot(332 - 0, 190 - 150 * 6.04 / 6.5, 5, 'hot'); t(318, 47, '6 GB', {a:'end', c:'hot', b:true});
```
It grows in a straight line. At the longest text this model accepts, one conversation needs 6 GB.
:::

## The formula

The [cache](@kv-cache) keeps a key and a value for every token, in every layer. So you multiply:

**layers x 2 x key/value heads x numbers per head x bytes per number**

All of it stands in the `config.json`, except the bytes: the cache is normally kept in 16 bits, so 2. Check the formula on Minnow, where you can weigh the real thing.

```python run hl=5-6
from minnow import load
import torch

m, c = load(), load().c
formula = (c.num_hidden_layers * 2 * c.num_key_value_heads
           * c.head_dim * 4)                  # 4 bytes: Minnow uses 32 bits
cache = m.empty_cache()
with torch.no_grad():
    m(torch.zeros(1, 100, dtype=torch.long), cache)
real = sum(x.nbytes for kv in cache for x in kv)
print("formula, one token:", formula, "bytes")
print("weighed, 100 tokens:", real, "bytes")
```

The two agree: about 1 KB for each token of Minnow. Now real models. The numbers come from their config files, read on 31 December 2026.

```python run
def per_token(layers, kv_heads, head_dim, size=2):
    return layers * 2 * kv_heads * head_dim * size

models = {"SmolLM2-135M": (30, 3, 64), "sarvam-30b": (19, 4, 64),
          "gpt-oss-120b": (36, 8, 64), "Qwen3-8B": (36, 8, 128)}
for name, c in models.items():
    b = per_token(*c)
    print(f"{name:13} {b / 1000:4.0f} KB a token, "
          f"{b * 8192 / 1e9:.2f} GB for 8,192 tokens")
```

Look at the order. gpt-oss-120b has 14 times more weights than Qwen3-8B, and only half its cache. **The size of the cache does not follow the size of the model.** It follows the number of layers and of key/value heads.

The formula is an upper limit when a model has [sliding windows](@other-shapes). In gpt-oss-120b every second layer looks back only 128 tokens ([config](https://huggingface.co/openai/gpt-oss-120b/raw/main/config.json)). A server that makes use of this keeps about 0.31 GB for the 8,192 tokens, not 0.60.

## How many people fit

::: hand A card of 24 GB
You run Qwen3-8B with 8-bit weights: 8.2 GB. Keep 1.5 GB free for the program. Each person has a conversation of 8,192 tokens. How many fit at the same moment?
---
24 - 8.2 - 1.5 = 14.3 GB for caches. One person needs 147,456 x 8,192 = 1.21 GB. 14.3 / 1.21 = 11.8, so **11 people**. With 2,048 tokens each it would be 47.
:::

```fig w=720 h=130 alt="A bar of 24 gigabytes: 8.2 for weights, eleven pieces of 1.21 for eleven people, 1.5 for the program and a small rest." cap="The 24 GB of the card, to scale. More than half of it holds conversations."
stack(20, 34, 680, 50, [['weights 8.2', 8.2, 'sand'], ...range(11, i => [String(i + 1), 1.208, 'neg']), ['1.5', 1.5, 'line']], {total:24});
under(20 + 680 * 8.2 / 24, 92, 20 + 680 * (8.2 + 13.29) / 24, 'eleven people with 8,192 tokens each');
```

## Three ways to make it smaller

1. **Fewer key/value heads.** Qwen3-8B has 32 query heads and shares 8 key/value heads between them. Without [sharing](@shared-heads), its cache would be four times larger. Only the maker of the model can choose this.
2. **Store a summary.** DeepSeek-V2 and V3 keep one short list per layer and rebuild keys and values from it ([multi-head latent attention](@shared-heads)). DeepSeek-V3's config names 512 + 64 = 576 numbers for it. Written out in full, the keys and values of its 128 heads would be 40,960 numbers: 71 times more.
3. **Fewer bits per number.** This one is yours to choose. vLLM has `--kv-cache-dtype`, llama.cpp has `-ctk` and `-ctv`. The KIVI paper went down to 2 bits and reports little change in quality.

::: trap "The model fits, so I'm fine"
A model that fills 23 of 24 GB does start. Then the second person arrives, or one person pastes a long document, and there is no room for the cache. Plan the weights **and** the conversations. The [fit calculator](@calculators) does both.
:::

::: exercise Does the long document fit?
sarvam-30b accepts 131,072 tokens. How large is the cache of one full conversation in 16 bits? And how large would it be if the model had the cache of Qwen3-8B per token?
---
```python run
print(f"sarvam-30b: {19 * 2 * 4 * 64 * 2 * 131072 / 1e9:.2f} GB")
print(f"with Qwen3-8B's cache: {147456 * 131072 / 1e9:.1f} GB")
```
Few layers (19) and few key/value heads (4) make long texts cheap. This is worth a look before you choose a model for long documents.
:::

::: quiz You double the length of every conversation. What happens to the memory?
- [ ] Weights and cache both double
- [ ] Nothing, the cache has a fixed size
- [x] The cache doubles, the weights stay the same
---
Weights are paid once, however many people come. The cache is paid per token and per person.
:::

::: recap
- One token costs layers x 2 x key/value heads x head size x bytes.
- For Qwen3-8B that is 147 KB, or 1.2 GB for 8,192 tokens.
- A larger model can have a smaller cache. Read the config.
- What is left after the weights decides how many people you can serve.
:::
