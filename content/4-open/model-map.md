---
title: The map of open models
lead: "From 135 million weights to 2.8 trillion, on one page. You learn to place any model by its name, and to see what the name leaves out."
docs: Models on Hugging Face | https://huggingface.co/models; Qwen4-35B-A3B | https://huggingface.co/Qwen/Qwen4-35B-A3B; Kimi-K3.1-Pro | https://huggingface.co/moonshotai/Kimi-K3.1-Pro
---
::: strip
```fig h=270 alt="Circles whose area shows the number of weights: Kimi K3.1 with 2.8 trillion is huge, gpt-oss-120b is small beside it, an 8B model is a dot."
ring(126, 128, 112, {fill:'neg', c:'n'}); t(126, 124, '2.8T', {b:true, size:24, c:'on'}); t(126, 146, 'Kimi K3.1', {size:14, c:'on'});
dot(284, 58, 22.9, 'pos'); t(284, 102, '117B', {b:true}); t(284, 119, 'gpt-oss-120b', {size:13, c:'soft'});
dot(284, 156, 6, 'hot'); t(284, 184, '8B', {b:true}); t(284, 201, 'Qwen3-8B', {size:13, c:'soft'});
dot(284, 224, .8, 'ink'); t(284, 244, '135M', {b:true}); t(126, 262, 'area = number of weights', {size:13, c:'soft'}); t(284, 261, 'SmolLM2', {size:13, c:'soft'});
```
All four are "open models". The largest has about 20,000 times as many weights as the smallest.

```fig h=270 alt="The name Qwen4-35B-A3B cut into parts: family and version, weights in the network, active weights."
t(180, 40, 'Qwen4-35B-A3B', {mono:true, size:26, b:true});
line(100, 54, 72, 92, {c:'neg'}); line(192, 54, 192, 142, {c:'hot'}); line(262, 54, 290, 92, {c:'pos'});
t(72, 112, 'family,\nversion 4', {c:'neg'}); t(192, 162, '35 billion weights\nin the network', {c:'hot'}); t(284, 112, '3 billion work\non each token', {c:'pos', size:14});
t(180, 222, 'nothing at the end: often a chat model.\n"-Base": it only continues text.', {size:14, c:'soft'});
```
A name tells you the family, the size, and how much of it works at a time.
:::

## Where the makers are

Each row is one maker, each dot is a model you can download. The scale is stretched: every step to the right is ten times more weights.

```fig w=720 h=478 alt="A map of open models by maker and size. Qwen and Mistral cover almost every size, Google stops at 31B, Kimi, GLM, MiniMax and DeepSeek have only very large ones."
const X = b => 172 + Math.log10(b / .1) / 4.5 * 530;
[[.1, '0.1B'], [1, '1B'], [10, '10B'], [100, '100B'], [1000, '1,000B']].forEach(([v, s]) => { line(X(v), 34, X(v), 470, {op:.45}); t(X(v), 22, s, {size:14, c:'soft'}); });
[['Hugging Face', [.135, 3]], ['Alibaba (Qwen)', [.8, 2, 4, 9, [27, 35], 125, 2400]], ['Google (Gemma)', [2.3, 4.5, 12, [26, 31]]], ['IBM (Granite)', [3, 8, 30]], ['India', [2.9, 17, 32, 105]], ['Ai2 (OLMo)', [7, 32]], ['Mistral', [3, 8, 14, [95, 119, 128], 422, 1000]], ['OpenAI (gpt-oss)', [21, 117]], ['NVIDIA (Nemotron)', [30, 550]], ['Meta (Muse)', [30, 816]], ['Z.ai (GLM)', [320, 754]], ['MiniMax', [428]], ['DeepSeek', [763, 1600]], ['Moonshot (Kimi)', [2800]]].forEach(([n, a], i) => {
  const y = 62 + i * 30.5; t(6, y + 4, n, {a:'start', size:14});
  a.forEach(v => { const l = [v].flat(); l.forEach(q => dot(X(q), y, 5, q < 10 ? 'hot' : q < 90 ? 'neg' : 'pos')); t(l.reduce((s, q) => s + X(q), 0) / l.length, y - 9, l.join(', '), {size:13, c:'soft'}); }); });
```

Three groups, and you will use them in the whole course:

- **Small, up to about 10B.** Runs on a laptop, sometimes a phone. See [Small models](@small-models).
- **Middle, about 10B to 80B.** One good graphics card, often in fewer bits.
- **Large, about 100B and up.** One strong data centre GPU at the lower end, whole machines at the upper end. See [Large models](@large-models).

The borders are ours. The numbers were read on the makers' pages on Hugging Face on 31 December 2026, and the [model table](@model-table) lists the main ones with licence, context and date. The row "India" holds BharatGen's Param-1 (2.9B) and Param2 (17B), and Sarvam's 30B and 105B.

Two patterns are worth remembering. Kimi, GLM, MiniMax and DeepSeek appear here only with very large models. Qwen and Mistral offer nearly every size. And Meta changed the name: its newest open-weight models are called **Muse**, while the newest Llama is still Llama 4 from April 2025.

## Read a name

| Piece of the name | What it says |
|---|---|
| `9B`, `135M` | number of weights, in billions or millions |
| `35B-A3B` | 35B in all, 3B **a**ctive for each token: a [mixture of experts](@experts) |
| `-Base` | after pretraining only: it continues text |
| `-Instruct`, `-it` | trained to follow instructions ("instruction tuned") |
| `-Thinking`, `-Think`, `-Reasoning` | writes a long reasoning part first |
| `-FP8`, `-NVFP4`, `-GPTQ-Int4`, `-GGUF` | the same model in fewer bits, or for other programs: see [Quantised files](@quant-formats) |
| `-DFlash`, `-EAGLE` | a small helper model for speed, not a model to talk to |

Makers do not all follow one rule. Google marks the chat model and leaves the base model plain: `gemma-4-12B` is base, `gemma-4-12B-it` is chat. Alibaba does the opposite: `Qwen3.5-9B` is chat, `Qwen3.5-9B-Base` is base.

::: predict The name says 35B. Two bytes for each weight make 70 GB. Is that the size of the download?
```python run
import re

seen = {"SmolLM2-135M": 0.269, "Qwen3.5-9B": 19.3, "Qwen3.8-27B": 55.6,
        "Qwen4-35B-A3B": 114, "sarvam-30b": 129, "gpt-oss-120b": 65.3}

for name, real in seen.items():
    number, unit = re.search(r"-([\d.]+)([BMT])", name, re.I).groups()
    billions = float(number) * {"M": 0.001, "B": 1, "T": 1000}[unit.upper()]
    guess = billions * 2                      # 16 bits are 2 bytes
    print(f"{name:14} from the name {guess:6.2f} GB, real {real:6.2f} GB")
```
---
Three of the six are far off, each for another reason. **Qwen4-35B-A3B** carries a lookup table of 20B numbers and a draft part of 2B beside the network, so the file holds 57B numbers. **sarvam-30b** has 32B weights, and they are stored with 4 bytes each. **gpt-oss-120b** is stored in about 4 bits. The name counts the network. The Files page counts the bytes, so look there before you download.
:::

::: trap Newest and largest is not best for you
The dots on the right of the map win most news stories. A model that you cannot run, or that needs two servers, does not help you. Begin at the left, and move right only when [your own test](@own-test) says so.
:::

::: exercise Decode three names
What do you know from the name alone? `gemma-4-26B-A4B-it`, `NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16`, `granite-4.2-3b`.
---
**gemma-4-26B-A4B-it**: Gemma, version 4, 26B weights with about 4B active, chat model. **Nemotron-3-Ultra-550B-A55B-BF16**: 550B in all, 55B active, 16 bits each, so about 1,100 GB. **granite-4.2-3b**: 3B weights. The name does not say if it is base or chat, so you have to open the page.
:::

::: quiz What does "A3B" in a name tell you about the memory you need?
- [ ] You need memory for 3B weights only
- [x] Nothing new: all weights must be in memory, the 3B decides the speed
- [ ] You need three times the memory
---
Each token uses only a few experts, but the next token may use others. So all of them must be ready. The active part tells you how much has to be read for each token.
:::

::: recap
- Open models reach from 0.1B to 2,800B weights. Small, middle and large need very different machines.
- The name gives family, size, active part, kind and number format.
- Base continues text. Instruct, it and Thinking answer.
- The real size is on the Files page, not in the name.
:::
