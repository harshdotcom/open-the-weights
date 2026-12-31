---
title: Where eight billion weights sit
lead: "With seven numbers from a settings file you can calculate how many weights a plain model has, almost to the last one, and how large its file is."
docs: "SmolLM2-135M config | https://huggingface.co/HuggingFaceTB/SmolLM2-135M/blob/main/config.json; Qwen3-8B config | https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json"
---
::: strip
```fig h=280 alt="Shares of the weights in three models. Minnow: 15 percent table, 23 attention, 62 feed-forward. SmolLM2-135M: 21, 20, 59. Qwen3-8B: 15, 18, 66."
[['Minnow', '217,664', 32768, 49152, 135168], ['SmolLM2-135M', '134,515,008', 28311552, 26542080, 79626240], ['Qwen3-8B', '8,190,735,360', 1244659712, 1509949440, 5435817984]].forEach(([n, s, a, b, c], i) => { const y = 40 + i * 80; t(16, y, n, {a:'start', b:true}); t(344, y, s, {a:'end', mono:true, size:14, c:'soft'});
  stack(16, y + 10, 328, 34, [['table', a, 'sand'], ['attention', b, 'neg'], ['feed-forward', c, 'pos']], {size:13}); });
```
Three models, from tiny to eight billion. The shares look much the same: the feed-forward layers hold about two thirds.

```fig h=280 alt="A square of side 1 for a model with width 1,000, and a square four times as large for width 2,000."
t(180, 26, 'twice as wide, four times the weights', {b:true, size:14.5});
box(40, 160, 70, 70, '', {fill:'neg'}); box(170, 90, 140, 140, '', {fill:'pos'});
t(75, 254, 'width 1,000', {size:14}); t(240, 254, 'width 2,000', {size:14}); t(75, 150, '1 million', {size:14, c:'neg'}); t(240, 80, '4 million', {size:14, c:'pos'});
```
Nearly every table in a block grows with the width on both sides. So width counts twice, the number of blocks only once.
:::

## A table is height times width

A weight table that turns 64 numbers into 176 has 64 x 176 = 11,264 weights. That is all there is to know. The rest is a list of the tables, with their sizes taken from the settings.

| Table | Size | How often |
|---|---|---|
| embedding | vocabulary x width | once, or twice if there is a separate output table |
| query | width x (heads x size of a head) | in each block |
| key, value | width x (sets x size of a head) | in each block, two tables |
| output of the heads | (heads x size of a head) x width | in each block |
| gate, up, down | width x inner width | in each block, three tables |
| norms | width | two in each block, one at the end |

::: hand One block of Minnow
Width 64, 4 heads of 16, 2 sets, inner width 176. How many weights has one block?
---
Query: 64 x 64 = 4,096. Key and value: 64 x 32 = 2,048 each. Output: 64 x 64 = 4,096. Attention together: **12,288**.

Feed-forward: 3 x 64 x 176 = **33,792**. Two norms: **128**.

The block: 12,288 + 33,792 + 128 = **46,208**. Four blocks, one table of 512 x 64 = 32,768 and a last norm of 64 give 184,832 + 32,768 + 64 = **217,664**.
:::

## Let the formula do it

```python run type
def count(vocab, width, inner, blocks, heads, sets, size, tied):
    attention = 2 * width * heads * size + 2 * width * sets * size
    feed = 3 * width * inner
    tables = vocab * width * (1 if tied else 2)
    norms = (2 * blocks + 1) * width
    return tables, blocks * attention, blocks * feed, norms

models = {
    "Minnow": (512, 64, 176, 4, 4, 2, 16, True),
    "SmolLM2-135M": (49152, 576, 1536, 30, 9, 3, 64, True),
    "Qwen3-8B": (151936, 4096, 12288, 36, 32, 8, 128, False),
}
for name, settings in models.items():
    parts = count(*settings)
    total = sum(parts)
    print(f"{name:13} {total:13,}  table {parts[0] / total:.0%}, "
          f"attention {parts[1] / total:.0%}, feed-forward {parts[2] / total:.0%}")
```

Check the first two. Minnow has 217,664 weights, exactly. SmolLM2-135M really has about 135 million: 134,515,008. Its weights take 269 MB on the Hub, which is 134.5 million x 2 bytes.

Qwen3-8B comes out 9,216 short. The transformers code for this model has one more small part: a norm for the queries and one for the keys, 128 weights each, in all 36 blocks. 2 x 128 x 36 = 9,216. So the exact total is 8,190,735,360.

You can ask the library too. On the device `meta`, a model has shapes but no numbers, so even a huge one costs no memory.

```python run
import torch
from transformers import LlamaConfig, LlamaForCausalLM

settings = LlamaConfig(vocab_size=49152, hidden_size=576,
    intermediate_size=1536, num_hidden_layers=30, num_attention_heads=9,
    num_key_value_heads=3, tie_word_embeddings=True)
with torch.device("meta"):
    m = LlamaForCausalLM(settings)
print(f"{m.num_parameters():,}")
```

::: idea From weights to gigabytes
Size of the file = number of weights x bytes per weight. With 2 bytes (BF16), 8.19 billion weights are 16.4 GB. With 4 bits, half a byte, about 4.1 GB. This one product decides [what fits on your GPU](@will-it-fit).
:::

## What the shares tell you

- **Small models carry a heavy table.** SmolLM2 spends 21% on its embedding table, because its vocabulary is large for its width. That is why small models usually tie the two tables. A separate one would cost another 28 million weights.
- **More heads cost nothing**, as long as the width of a head shrinks. More **sets** of keys and values do cost.
- **Width is expensive.** Twice the width and inner width give four times the weights in each block. Twice the blocks give twice the weights.

::: trap The name is not the count
"8B" is a rounded name. Some names leave whole parts out: Qwen4-35B-A3B holds 57 billion numbers on the Hub, because it also has a large lookup table and a small helper model. Multiply the wrong number and the model doesn't fit. Trust the count or the file sizes on the model's page, not the name.
:::

::: exercise Hit one billion
Design a model with a vocabulary of 50,000, tied tables, 24 blocks, 16 heads, 4 sets, and an inner width of 2.75 times the width. The size of a head is the width divided by 16. How many weights do you get for a width of 1,536, and for 2,048? Which width would you take for one billion?
---
```python run
def count(vocab, width, inner, blocks, heads, sets, size):
    block = 2 * width * size * (heads + sets) + 3 * width * inner + 2 * width
    return vocab * width + blocks * block + width

for width in (1536, 1856, 2048):
    n = count(50_000, width, int(2.75 * width), 24, 16, 4, width // 16)
    print(f"width {width}: {n / 1e6:7,.0f} million, {n * 2 / 1e9:.2f} GB in BF16")
```
The first is too small, the second too large. 1,856 is 16 x 116 and lands at 982 million. Going from 1,536 to 2,048 adds a third to the width and 73% to the weights: width counts nearly twice.
:::

::: quiz A maker doubles the number of blocks and changes nothing else. What happens to the number of weights?
- [ ] It grows four times
- [x] It nearly doubles, because the tables outside the blocks stay the same
- [ ] It stays the same, because all blocks are alike
---
All blocks have the same shape but each has its own weights. The embedding table and the last norm exist once, so the total grows a little less than twice.
:::

::: recap
- A weight table has height times width weights. A model is a list of tables.
- Feed-forward layers hold about two thirds, attention a fifth, the table the rest.
- Width counts squared, blocks count once.
- Weights x bytes per weight = the size of the file.
:::
