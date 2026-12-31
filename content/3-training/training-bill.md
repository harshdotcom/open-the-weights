---
title: What a training run costs
lead: "GPU-hours times a price: that is most of the bill. You check the numbers that makers published, and find out what you could afford yourself."
docs: OLMo 3, with its own cost estimate | https://arxiv.org/html/2512.13961; Llama 3.1 405B model card | https://huggingface.co/meta-llama/Llama-3.1-405B
---
::: strip
```fig h=280 alt="GPU-hours as areas: Llama 3.1 405B 30.84 million, DeepSeek-V3 2.79 million, OLMo 3 32B 0.98 million, SmolLM3 0.22 million."
const k = 29, S = [[30.84, 'Llama 3.1 405B', '30.8 million', 'neg'], [2.788, 'DeepSeek-V3', '2.8 million', 'pos'], [.98, 'OLMo 3 32B', '1.0 million', 'sand'], [.221, 'SmolLM3 3B', '0.2 million', 'hot']]; t(180, 24, 'GPU-hours, true to scale', {b:true});
const s = S.map(q => Math.sqrt(q[0]) * k); box(12, 48, s[0], s[0], '30.8 million', {fill:'neg', sub:'Llama 3.1 405B', r:4});
let y = 48; S.slice(1).forEach(([v, n, l, c], i) => { const z = s[i + 1]; box(188, y, z, z, '', {fill:c, r:3}); t(188 + z + 9, y + Math.min(z / 2, 12) + 3, n, {a:'start', size:13.5}); t(188 + z + 9, y + Math.min(z / 2, 12) + 21, l, {a:'start', size:13, c:'soft'}); y += Math.max(z, 34) + 24; });
```
Each area is the GPU time that the maker states, or that follows from GPUs x days.

```fig h=280 alt="From weights and tokens to calculations, to GPU-hours, to money."
[['weights x tokens x 6', 'sand', 'calculations'], ['divide by GPU speed x 1/3', 'card', 'GPU-hours'], ['times price per hour', 'hot', 'the bill']].forEach(([a, c, d], i) => { box(40, 22 + i * 84, 280, 44, a, {fill:c, size:15.5}); arrow([180, 68 + i * 84], [180, 88 + i * 84], {c:'soft'}); if (i < 2) t(194, 83 + i * 84, d, {a:'start', size:14, c:'soft'}); }); t(180, 272, 'the bill', {b:true});
```
Three small sums. The "one third" is the part that people forget.
:::

## Check a real one

Start with [the rule of 6](@scaling-laws): calculations = 6 x weights x tokens. An H100 does 990 million million calculations a second in BF16, says its data sheet (half of the number that NVIDIA prints for the "sparse" case, where half of all numbers are zero). Then ask how much of that speed the published runs really got.

```python run
H100 = 990e12                     # BF16 calculations per second, data sheet
runs = [("Llama 3.1 405B", 405e9, 15e12, 30.84e6),
        ("DeepSeek-V3", 37e9, 14.8e12, 2.788e6),     # active weights only
        ("SmolLM3 3B", 3e9, 11.2e12, 384 * 24 * 24)]

for name, weights, tokens, hours in runs:
    work = 6 * weights * tokens
    used = work / (hours * 3600 * H100)
    print(f"{name:15} {work:.1e} calculations  {hours / 1e6:6.2f}M hours"
          f"  {used:.0%} of the data sheet")
```

Three teams, three sizes, and all of them near a quarter or a third. The rest goes to waiting for memory, for other GPUs, for restarts. Read the DeepSeek line as a rough one. They used the H800, for which we took the H100's number. They also did [most large products in FP8](https://arxiv.org/pdf/2412.19437), and measured against the FP8 speed, which is twice as high, the share is only half. **For your own plans, count on 30% of the data sheet.** That is our reading of these runs, not a law.

DeepSeek-V3 has 671 billion weights, more than Llama's 405. Its bill is 11 times smaller, mostly because [only 37 billion work on each token](@experts).

## Put a price on it

```python run
price = 2.0                       # dollars for one H100-hour
for name, hours in [("Llama 3.1 405B", 30.84e6), ("DeepSeek-V3", 2.788e6),
                    ("OLMo 3 32B, main phase", 0.98e6),
                    ("SmolLM3 3B", 384 * 24 * 24)]:
    print(f"{name:23} ${hours * price / 1e6:6.2f} million")

energy = 30.84e6 * 0.7            # 700 watts each, in kilowatt-hours
print(f"\nLlama 3.1 405B, GPUs alone: {energy / 1e6:.1f} million kWh")
```

Two dollars is the price that the OLMo 3 paper uses. It comes to about 2.75 million dollars for the whole of its 56 days, all phases included. If you rent without a contract, you pay more: between $2.70 and $11.68 for one hour of one H100 in the price lists that we [read on 31 December 2026](@provider-prices). The dearest of them only rent out whole servers with 8 GPUs. On the Indian government's IndiaAI portal the rate for an approved project was ₹153 an hour.

::: trap "They trained it for 5 million dollars"
Such a number is the last successful run, times a rented price. It leaves out the failed runs, the many small experiments before it, the people and the data. Some figures also leave out the [training after pretraining](@life-of-a-model). The papers of DeepSeek-V3 and OLMo 3 say openly that the experiments are not in their figures. Ask of every price: which phase, which hours, which rate?
:::

## What is in reach for you

::: hand A small model of your own
You want to train a model with 135 million weights (the size of SmolLM2-135M) on 10 billion tokens. Count on 30% of an H100, which is about 300 million million calculations a second, and $3 an hour. What do you pay?
---
6 · 135,000,000 · 10,000,000,000 = 8.1 · 10¹⁸ calculations. Divided by 3 · 10¹⁴ per second that is 27,000 seconds, or 7.5 hours. At $3 an hour: $22.50. So a tiny model from zero is within reach of one person. Its quality will be that of a tiny model with little text.
:::

For anything useful at work, start from weights that somebody else has paid for. SmolLM3 took about 221,000 GPU-hours. A [LoRA fine-tune](@tune-small) of a model of that size is counted in hours on one GPU. This is what open weights give you: the expensive part is done.

::: exercise Minnow on an H100
Minnow has 217,664 weights and read 15.36 million tokens. How long would an H100 need by the same sum? Why is that number a fantasy?
---
```python run
work = 6 * 217_664 * 15.36e6
print(f"{work:.1e} calculations")
print(f"{work / (0.3 * 990e12) * 1000:.0f} milliseconds on an H100, on paper")
print(f"{work / 240 / 1e9:.0f} billion a second on our processor, 4 minutes")
```
In reality it would take far longer, because 5,000 steps must still be started one after the other, and each is too small to fill the GPU. A GPU is fast only when there is [enough work at the same time](@why-gpu).
:::

::: quiz A blog says: "We trained a model with 100 billion active weights on 10 trillion tokens in 200,000 H100-hours." Do you believe it?
- [ ] Yes, large labs are that good
- [x] No, that would need more than 8 times the full speed of the data sheet
- [ ] It cannot be checked
---
6 x 100 billion x 10 trillion = 6 · 10²⁴ calculations. 200,000 hours at the full 990 million million a second give only 7.1 · 10²³. One line of arithmetic is enough to doubt a headline.
:::

::: recap
- Calculations = 6 x weights that work on a token x tokens.
- Real runs reach about a quarter to a third of the GPU's data sheet.
- Bill = GPU-hours x price. Published prices leave out experiments, people and failed runs.
- Training from zero is for a few. Changing an open model is for nearly everyone.
:::
