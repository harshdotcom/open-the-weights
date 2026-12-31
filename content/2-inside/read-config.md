---
title: Read a model in twenty lines
lead: "Every open-weight model comes with a small settings file. After this you open one and say how large the model is, what its cache costs, and what is unusual about it."
docs: "Qwen3-8B config.json | https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json; SmolLM2-135M config.json | https://huggingface.co/HuggingFaceTB/SmolLM2-135M/blob/main/config.json"
---
::: strip
```fig h=290 alt="Lines of a settings file, each with a short note of what it decides: width, blocks, heads, shared sets and longest text."
[['hidden_size: 4096', 'width'], ['num_hidden_layers: 36', 'blocks'], ['num_attention_heads: 32', 'heads'], ['num_key_value_heads: 8', 'sets'], ['head_dim: 128', 'head size'], ['intermediate_size: 12288', 'inner width'], ['vocab_size: 151936', 'tokens']].forEach(([k, n], i) => { const y = 34 + i * 36; t(14, y, k, {a:'start', mono:true, size:14}); t(346, y, n, {a:'end', size:14, c:'pos'}); if (i < 6) line(14, y + 12, 346, y + 12, {c:'line', sw:1}); });
t(180, 282, 'from the file of Qwen3-8B', {size:13.5, c:'soft'});
```
Seven lines say almost everything about the size and the memory of a model.

```fig h=290 alt="Four models drawn to scale, width across and number of blocks upwards: SmolLM2-135M thin, SmolLM3-3B and Qwen3-8B wider, gemma-4-31B widest and tallest."
let x = 32; const u = 110 / 5376, v = 200 / 60;
[['SmolLM2', '135M', 576, 30, 'soft', 44], ['SmolLM3', '3B', 2048, 36, 'neg', 18], ['Qwen3', '8B', 4096, 36, 'pos', 12], ['Gemma 4', '31B', 5376, 60, 'hot', 0]].forEach(([n, s, w9, l, c, gap]) => { const W = w9 * u, H = l * v; box(x, 232 - H, W, H, '', {fill:c, r:3}); const m = x + W / 2; t(m, 252, n, {size:13}); t(m, 270, s, {size:13, c:'soft'}); x += W + gap; });
t(20, 24, 'up: blocks, across: width', {a:'start', size:14, c:'soft'});
```
Four real models, drawn from their settings files. From the smallest to the largest the width grows ninefold, the number of blocks only doubles.
:::

## Open one

Next to the weights of a model lies `config.json`. The program that loads the model reads it first, to know how large to make each table. Minnow has one too.

```sh run
$ cat minnow-base/config.json
```

You know nearly every line by now.

| Key | What it says | Where you met it |
|---|---|---|
| `hidden_size` | numbers per token on the main road | [road](@norm-residual) |
| `num_hidden_layers` | number of blocks | [whole model](@whole-model) |
| `num_attention_heads`, `head_dim` | heads, numbers in each | [heads](@many-heads) |
| `num_key_value_heads` | sets of keys and values | [shared heads](@shared-heads) |
| `intermediate_size` | inner width of the feed-forward layer | [feed-forward](@feed-forward) |
| `vocab_size` | rows of the embedding table | [tokens](@tokens) |
| `max_position_embeddings` | longest text it was prepared for | [positions](@positions) |
| `rope_theta` | how slowly the slow hands turn | [positions](@positions) |
| `tie_word_embeddings` | one table for both ends, or two | [whole model](@whole-model) |
| `dtype` | number format of the weights in the file | [formats](@number-formats) |

## Let a program read it

Different makers use different words for the same thing, and leave out what they think is obvious. A small reader has to cope with that. The values here are copied from the files on the Hub (read on 31 December 2026).

```python run type hl=3-4
def describe(name, c):
    heads = c["num_attention_heads"]
    size = c.get("head_dim") or c["hidden_size"] // heads
    sets = c.get("num_key_value_heads", heads)
    experts = next((c[k] for k in ("num_experts", "n_routed_experts",
                                   "num_local_experts") if c.get(k)), 0)
    cache = 2 * c["num_hidden_layers"] * sets * size * 2
    print(f"{name}: {c['num_hidden_layers']} blocks, width {c['hidden_size']}, "
          f"{heads} heads of {size}, {sets} sets")
    print(f"   {cache / 1e3:.0f} kB of cache per token, "
          f"longest text {c['max_position_embeddings']:,}"
          + (f", {experts} experts, {c['num_experts_per_tok']} at work"
             if experts else ""))

describe("SmolLM2-135M", dict(hidden_size=576, num_hidden_layers=30,
    num_attention_heads=9, num_key_value_heads=3,
    max_position_embeddings=8192))
describe("Qwen3-8B", dict(hidden_size=4096, num_hidden_layers=36,
    num_attention_heads=32, num_key_value_heads=8, head_dim=128,
    max_position_embeddings=40960))
describe("gpt-oss-120b", dict(hidden_size=2880, num_hidden_layers=36,
    num_attention_heads=64, num_key_value_heads=8, head_dim=64,
    max_position_embeddings=131072, num_local_experts=128,
    num_experts_per_tok=4))
```

The cache is counted with 2 bytes per number. From six lines of text you now know that gpt-oss-120b, a much larger model than Qwen3-8B, needs half the cache per token. That is an upper limit: half of its blocks look back only 128 tokens.

## Four things that trip people up

::: trap Calculating the head size yourself
Old guides say: head size = `hidden_size` divided by the number of heads. For SmolLM2 this works, 576 / 9 = 64, and its file has no `head_dim`. For gpt-oss-120b it gives 2,880 / 64 = 45, but the file says 64. For Gemma 4 31B it gives 168, and the file says 256. If `head_dim` is there, use it. If you don't, your cache sum is wrong and nobody warns you.
:::

- **The settings may lie one level deeper.** Models that also read images keep the language part under `text_config`.
- **The same idea has several names.** Experts are `num_experts`, `n_routed_experts` or `num_local_experts`. When the keys `kv_lora_rank` and `q_lora_rank` appear, the model uses [MLA](@shared-heads), and the simple cache sum does not apply.
- **`dtype` decides the download.** Sarvam-30B is stored with 4 bytes per weight (`float32`), so its files take 129 GB. With 2 bytes they would take half.

Here is one with most of these at once. In the file of DeepSeek-V3 you find:

```json
{"hidden_size": 7168, "num_hidden_layers": 61, "num_attention_heads": 128,
 "num_key_value_heads": 128, "kv_lora_rank": 512, "qk_rope_head_dim": 64,
 "n_routed_experts": 256, "n_shared_experts": 1, "num_experts_per_tok": 8,
 "vocab_size": 129280, "tie_word_embeddings": false}
```

It names 128 sets for 128 heads, which looks like a huge cache. But `kv_lora_rank` tells you that it keeps only 512 + 64 numbers per token in each block. And `n_shared_experts` is one more expert that every token uses, beside the 8 that the router picks.

::: exercise Which file is it?
A settings file says: width 2,048, 36 blocks, 16 heads, 4 sets, vocabulary 128,256, `tie_word_embeddings` true, inner width 11,008. There is no `head_dim`. About how many billion weights does the model have?
---
```python run
width, blocks, heads, sets, inner, vocab = 2048, 36, 16, 4, 11008, 128256
size = width // heads
block = 2 * width * size * (heads + sets) + 3 * width * inner + 2 * width
total = vocab * width + blocks * block + width
print(f"head size {size}, {total:,} weights, {total * 2 / 1e9:.2f} GB in BF16")
```
About 3 billion: it is SmolLM3-3B. The weights on the Hub take 6.17 GB. Its inner width is more than 5 times the width (3 times in Qwen3-8B), so 79% of its weights sit in the feed-forward layers.
:::

::: quiz You change max_position_embeddings in the file from 8,192 to 100,000. What do you get?
- [x] A model that accepts longer texts but handles them badly
- [ ] A model that understands texts of 100,000 tokens
- [ ] An error, because the tables no longer fit
---
With turned positions no table depends on this number, so nothing fails. But the weights never practised such distances. You saw what happened to Minnow after its trained length.
:::

::: recap
- `config.json` holds the shape of a model. The weights hold what it knows.
- Width, blocks, heads, sets and head size are enough for size and cache.
- Use `head_dim` when it is there.
- Look for `text_config`, expert keys and `kv_lora_rank` before you calculate.
:::
