---
title: When a large model is worth it
lead: "Models of 100B to 2.8T weights need anything from one strong GPU to several servers. You learn what they really ask for, and how to find out for a few rupees whether you need one."
docs: gpt-oss-120b | https://huggingface.co/openai/gpt-oss-120b; Sarvam-105B | https://huggingface.co/sarvamai/sarvam-105b; Nemotron 3 Ultra | https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16
---
::: strip
```fig h=280 alt="280 squares stand for the 2,800 billion weights of Kimi K3.1. About ten of them are lit, the part that works on one token."
t(180, 24, 'Kimi K3.1: 2,800B weights', {b:true});
const lit = [13, 41, 66, 90, 118, 147, 171, 203, 236, 262]; range(280, i => { const x = 40 + (i % 28) * 10, y = 40 + Math.floor(i / 28) * 19; path(`M${x} ${y}h8v16h-8z`, {fill: lit.includes(i) ? 'pos' : 'neg', c:'n', op: lit.includes(i) ? 1 : .35}); });
t(180, 252, '1 square = 10B weights', {size:13, c:'soft'}); t(180, 271, '104B work on each token, all must be loaded', {size:14, c:'pos'});
```
Large models today are mixtures of experts. The memory must hold everything, the speed depends on the lit part.

```fig h=280 alt="Size of the files: gpt-oss-120b 65 GB fits one H100, DeepSeek V4.1 Flash 510 and GLM-5.4 780 fit one server with 1,128 GB, Kimi K3.1 with 1,560 does not."
t(180, 24, 'files, GB, against real machines', {b:true}); const X = v => 100 + v * .148;
line(X(1128), 42, X(1128), 236, {dash:true, c:'hot'}); t(X(1128), 254, 'one server,\n8 x H200', {size:13, c:'hot'}); line(X(80), 42, X(80), 236, {dash:true, c:'hot'}); t(X(80), 254, 'one\nH100', {size:13, c:'hot'});
[['gpt-oss-120b', 65], ['DeepSeek\nV4.1-Flash', 510], ['GLM-5.4', 780], ['Kimi K3.1', 1560]].forEach(([n, v], i) => { const y = 50 + i * 48; t(94, y + (i === 1 ? 11 : 20), n, {a:'end', size:13}); box(100, y, v * .148, 28, '', {fill:'neg', r:3}); t(i === 3 ? X(v) - 8 : X(v) + 10, y + 19, v.toLocaleString('en'), {a:i === 3 ? 'end' : 'start', c:i === 3 ? 'on' : 'ink', free:true}); });
```
A file of 65 GB and a file of 1,560 GB are both "large models". They live in different worlds.
:::

## Three kinds of large

The word covers a factor of nearly thirty in size. Split it by the machine:

| Kind | Examples, total and active weights | What the files or the makers ask for |
|---|---|---|
| **One strong GPU** | [gpt-oss-120b](https://huggingface.co/openai/gpt-oss-120b) (117B, 5.1B), [Mistral 5 Nano](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) (95B, 6.7B) | 80 GB for gpt-oss, one H100 or H200 for Mistral |
| **One server with 8 GPUs** | [Nemotron 3 Ultra](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16) (550B, 55B), [Mistral 5 Flash](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview) (422B, 24B), [DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (763B in the files) | at least 8 x H200 or 8 x B200 for Nemotron; 8 x H100 or 4 x H200 for Mistral |
| **Several servers or a rack** | [Kimi K3.1-Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro) (2.8T, 104B), [Qwen3.8-Max](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B) (2.4T, 95B) | files of 1.56 TB and 4.89 TB |

Read on 31 December 2026. Between them stand [Muse Spark Open](https://huggingface.co/meta-models/Muse-Spark-Open-816B-A42B) (816B), [GLM-5.4](https://huggingface.co/zai-org/GLM-5.4) (754B, files of about 780 GB) and [Mistral Large 4](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B) (1T, 1.06 TB).

From India: [Sarvam-105B](https://huggingface.co/sarvamai/sarvam-105b), Apache 2.0, for 22 Indian languages and English, with 10.3B active weights. Its files take 424 GB because each weight is stored in 4 bytes. In 16 bits it needs about 210 GB. Its examples split it over 4 and over 8 GPUs, and an [update](https://huggingface.co/sarvamai/sarvam-105b-1711) with 4-bit files exists.

## Count the GPUs

The first question for any large model: how many GPUs only to hold it? Take the size of the files, and leave some room for the cache.

```python run
from math import ceil

files = {"gpt-oss-120b": 65.3, "DeepSeek-V4.1-Flash": 510, "GLM-5.4": 780,
         "Mistral-Large-4": 1060, "Kimi-K3.1-Pro": 1560}       # GB
gpus = {"H100": 80, "H200": 141, "B300": 270}                  # GB each

for model, size in files.items():
    need = [f"{ceil(size / (memory * 0.85)):3} x {gpu}" for gpu, memory in gpus.items()]
    print(f"{model:20}", " or ".join(need))
```

These are the smallest numbers, with 15% left free (our rule of thumb). Servers are sold with 8 GPUs, and engines like to cut a model into 2, 4 or 8 equal parts, so 5 becomes 8, and 14 becomes 16. How the cutting works is in [One big model, one server](@big-one-server).

## What does it give you?

More weights hold more facts. A large model also tends to keep a long plan together: many steps, several tools, a big code base. For a narrow task that a small one does well, it gives nothing except a higher bill.

| Worth a try | Not worth it |
|---|---|
| Agents that work for many steps without help | Sorting, extracting, short rewrites |
| Hard code changes across many files | Answers from one page that you supply |
| Rare facts, many languages, many subjects at once | A task where a tuned 9B passes your test |
| Making training examples for a small model, if the [licence](@licences) allows it | "To be safe", without having tested |

## Try before you rent

You can test a large open-weight model without any GPU of your own. Several companies run them and charge by the token. [Together](https://www.together.ai/pricing) listed GLM-5.3 at $1.26 for a million tokens in and $3.96 for a million out (price list of 30 December 2026).

::: hand What do 20 test questions cost?
Each question has 2,000 tokens, each answer 1,000, with any reasoning part included. Use the prices above.
---
In: 20 x 2,000 = 40,000 tokens, 0.04 x $1.26 = $0.05. Out: 20 x 1,000 = 20,000 tokens, 0.02 x $3.96 = $0.08. Together **about 13 cents**.

Now the other way. A server with 8 H200 at [$5.40 per GPU-hour](https://nebius.com/prices) costs $43.20 an hour, used or not. For that money you could buy about 11 million tokens of answers. So the order is: test through an API, then decide about your own machine in [Rent, own or call](@api-rent-own).
:::

If your texts are private, do the test with invented ones, or ask the provider in writing what they keep.

::: trap "Only 5B active, so it runs on my laptop"
gpt-oss-120b uses 5.1B of its weights for each token. That makes it quick for its size, not small. All 117B must be in memory: 65 GB. The active number never answers the question "does it fit?".
:::

::: exercise Sarvam-105B in 4 bits
How many GB are its weights in 4 bits? Does one H100 with 80 GB hold them, and what is left?
---
105 x 4 / 8 = 52.5 GB, in practice a few GB more. One H100 holds them, with about 25 GB left for the cache and the program. In 16 bits (210 GB) three would hold the weights with very little left (240 GB), so you would take 4. Because the update with 4-bit files exists, you would look for that one first.
:::

::: quiz Your tuned 9B model passes 19 of your 20 test questions. A 750B model passes 20. What do you do?
- [ ] Rent a server for the 750B model, because it is better
- [x] Look at the one failure, and keep the small model unless that case matters a lot
- [ ] Train the small model for ten times longer
---
One question of twenty is not a proven difference, and the large model costs many times more. You will see how little 20 questions can prove in [Build your own test](@own-test).
:::

::: recap
- Large means anything from one GPU (about 65 GB of files) to several servers (1,560 GB and more).
- All weights must fit in memory. The active part decides the speed.
- It pays for long, hard, broad work. For narrow work a small model is the better tool.
- Test it through an API for a few cents before you rent anything.
:::
