---
title: The speed limit of writing
lead: "Divide two numbers, and you know the fastest that any machine can write with a model, before you buy or rent it."
docs: Mastering LLM Techniques, Inference Optimization | https://developer.nvidia.com/blog/mastering-llm-techniques-inference-optimization/
---
::: strip
```fig h=250 alt="A wide store of weights is connected to the calculators by a pipe. The pipe decides the speed."
box(16, 46, 112, 150, 'memory', {c:'neg', sub:'all weights\n35 GB'}); box(262, 76, 82, 90, 'cores', {c:'pos', sub:'waiting'});
path('M130 92H260M130 150H260', {c:'hot', sw:2.5}); for (let i = 0; i < 6; i++) heat(-1, 1, 138 + i * 20, 104, 15, 15); for (let i = 0; i < 6; i++) heat(-.7, 1, 138 + i * 20, 124, 15, 15);
t(195, 78, '3,350 GB/s', {c:'hot', b:true, size:14}); t(195, 178, 'bandwidth', {c:'soft', size:14});
t(180, 230, 'one token = the whole store, once', {});
```
For each new token, all the weights must pass through this pipe. The pipe is called memory bandwidth.

```fig h=250 alt="The most tokens per second for a 70 billion model at 4 bits: from 8 on a DGX Spark to 220 on a B200."
t(180, 24, '70B model, 35 GB: at most', {b:true});
bars(6, 40, [['DGX Spark', 273 / 35, 'neg'], ['M5 Max', 614 / 35, 'neg'], ['RTX PRO 6000', 1597 / 35, 'neg'], ['H100', 3350 / 35, 'neg'], ['H200', 4800 / 35, 'neg'], ['B200', 7700 / 35, 'neg']], {lw:118, w:178, rh:30, fmt:v => String(Math.round(v))});
t(180, 242, 'tokens a second, one person', {c:'soft', size:13.5});
```
The same model on six machines. Nothing but the width of the pipe changes.
:::

## One division

You saw [why writing waits for memory](@two-phases): a pass for one token uses every weight, and it uses it for a single multiplication and addition. The [cache](@kv-cache) saves you from reading old tokens again, but it cannot save you from fetching the weights again. The chip can't hold them all beside its cores, so they come from memory each time.

So the best possible speed is

**tokens a second = memory bandwidth / bytes read for one token**

For a dense model, "bytes read for one token" is the size of its weights, plus the cache of the conversation. A model of 70 billion weights in 4 bits is 35 GB. An H100 moves 3,350 GB a second. 3,350 / 35 = 96 tokens a second. No program, however clever, writes faster than this for one person with one token per pass.

Test the claim on this computer. The layer below has half a gigabyte of weights, too much for the small fast memory near the core.

```python run vary
import time, torch

torch.set_grad_enabled(False); torch.set_num_threads(1)
layer = torch.randn(8000, 16000)               # 128 million weights
size = layer.nbytes / 1e9

def fastest(job):
    times = []
    for _ in range(5):
        start = time.perf_counter(); job()
        times.append(time.perf_counter() - start)
    return min(times)

flat = layer.flatten()
speed = size / fastest(lambda: flat @ flat)    # read it all, once
token = torch.randn(16000)
real = fastest(lambda: layer @ token)          # read and calculate
print(f"weights {size:.2f} GB, memory gives {speed:.1f} GB/s")
print(f"predicted {size / speed * 1000:.0f} ms, measured {real * 1000:.0f} ms")
```

The time to multiply is about the time to read. The calculation itself hides behind the reading. (A few milliseconds up or down are noise: other programs use the same memory.)

::: note This is a ceiling, not a forecast
Bandwidth is from NVIDIA's, AMD's and Apple's data sheets, read on 31 December 2026 ([full table](@gpu-table)). Real systems stay below it, because memory is never used perfectly and there is other work between the passes. A result **above** it means that some trick is at work, or that someone counts many people together.
:::

## Three ways under the limit

The formula has two parts, so there are few honest ways to write faster.

- **Fewer bytes per weight.** Half the bits, half the bytes, twice the limit. That is [quantisation](@fewer-bits).
- **Fewer weights per token.** A [mixture of experts](@experts) uses only a few of its experts for each token. gpt-oss-120b has 117 billion weights and uses 5.1 billion of them.
- **More bandwidth.** A different machine.

```python run
machines = {"DGX Spark": 273, "RTX PRO 6000": 1597, "H100": 3350}
file_gb = 65.3                       # gpt-oss-120b as published
active_gb = file_gb * 5.1 / 117      # the part one token uses, roughly
print(f"one token reads about {active_gb:.1f} GB of {file_gb} GB")
for name, bandwidth in machines.items():
    print(f"{name:13} all weights {bandwidth / file_gb:4.0f}/s"
          f"   active only {bandwidth / active_gb:5.0f}/s")
```

This is why a mixture of experts can run well on a desk computer with much memory and a thin pipe. It must **hold** 65 GB, but **read** about 3 for each token. The second column is a rough ceiling: other limits come first when it gets this high.

::: trap Comparing GPUs by their operations per second
A new card with twice the operations and the same bandwidth writes no faster for one person. NVIDIA's B300 has more memory than the B200 but the same bandwidth: it fits more, and it doesn't read faster. Look for GB/s, not for FLOPS or TOPS.
:::

::: predict A long conversation has filled 6 GB of cache. Qwen3-8B in 8 bits has 8.2 GB of weights, on an RTX 4090 with 1,008 GB/s. What happens to the limit?
```python run
print(f"empty cache: {1008 / 8.2:.0f} tokens a second")
print(f"full cache:  {1008 / (8.2 + 6.0):.0f} tokens a second")
```
---
It falls from 123 to 71. Every new token compares itself with **all** old keys, so the whole cache passes through the pipe too. That is why long chats become slower towards the end.
:::

::: exercise Choose the machine
You want at least 25 tokens a second for one person, with a dense 32B model in 4 bits (16 GB). Which bandwidth do you need as a minimum? Assume you reach 60% of the ceiling. Is a DGX Spark (273 GB/s) enough? An RTX 3090 (936 GB/s)?
---
25 x 16 = 400 GB/s at the ceiling. With 60% you need 400 / 0.6 = 667 GB/s. The Spark is too slow for this model: 273 / 16 = 17 at the very best. The RTX 3090 has the speed: 936 / 16 = 58 at best, about 35 at 60%. And 16 GB fits in its 24 GB. The 60% is an assumption for this sum, not a measurement.
:::

::: quiz A shop's server writes 6,000 tokens a second with a 35 GB model on one H100. The ceiling is 96. What is the most likely reason?
- [x] It serves many people together, and 6,000 is the sum
- [ ] The data sheet is wrong
- [ ] It uses a faster programming language
---
The weights pass through the pipe once per pass, but one pass can serve many people. The limit is about one person. How to share a pass is the idea behind [batching](@batching).
:::

::: recap
- Tokens a second for one person: at most bandwidth / bytes read per token.
- For a dense model you read all weights and the cache of the conversation.
- Fewer bits, fewer active weights or more bandwidth raise the limit. More computing power does not.
:::
