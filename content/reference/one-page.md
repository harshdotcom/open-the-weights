---
title: Sums on one page
lead: "Every formula of the course, each with one worked number. Press the question to open the lesson that explains it."
---
GB is a thousand million bytes. A **weight** is one number of the model. Most sums here are first estimates: they tell you what is possible, and a test tells you what is true. Prices and specifications come from the [GPU table](@gpu-table) and the [provider table](@provider-table), read on 31 December 2026.

## Words and chances

| Question | Sum | Worked number |
|---|---|---|
| [How much do two lists agree?](@vectors) | dot product: multiply pair by pair, then add | [1, 2] and [3, -1]: 3 - 2 = **1** |
| [Scores to chances](@softmax) | softmax: `e^score / sum of all e^score` | scores 2, 1, 0 give **0.665, 0.245, 0.090** |
| [With a temperature](@sampling) | divide each score by T first | T = 0.5: **0.867, 0.117, 0.016** |
| [How wrong was the guess?](@loss) | loss = `-ln(chance of the right token)` | chance 0.25: loss **1.386** |
| [How many choices does it waver between?](@loss) | perplexity = `e^loss` | loss 1.386: **4** choices |
| [Loss of a model that knows nothing](@loss) | `ln(number of tokens it knows)` | Minnow, 512 tokens: **6.24** |

## Inside the model

| Question | Sum | Worked number |
|---|---|---|
| [What does attention return?](@queries-keys) | `softmax(Q × K / √d) × V`, d = numbers in one key | query [1, 0], keys [1, 0] and [0, 1], values 10 and 20: weights 0.670 and 0.330, result **13.3** |
| [How wide is one head?](@many-heads) | hidden size / heads, unless the file gives `head_dim` | Qwen3-8B: 4,096 / 32 = **128** |
| [How far does a pair turn?](@positions) | angle = `position × theta^(-2i / d)` | position 3, pair i = 1, d = 16, theta 10,000: **0.949** radians |
| [Keep numbers in range](@norm-residual) | RMSNorm: `x / √(mean of x²)`, times a learned weight | [3, 4]: root mean square 3.536, result **[0.849, 1.131]** |
| [The feed-forward layer](@feed-forward) | `down(silu(gate(x)) × up(x))`, `silu(x) = x / (1 + e^-x)` | silu(1) = **0.731** |
| [How many weights in all?](@count-weights) | word table + blocks × (attention + feed-forward + norms) + last norm | Minnow: 32,768 + 4 × (12,288 + 33,792 + 128) + 64 = **217,664** |

The norm divides by a tiny bit more than the root mean square, so that it never divides by zero.

## Training

| Question | Sum | Worked number |
|---|---|---|
| [Which way is down?](@one-weight) | slope ≈ `(loss(w + h) - loss(w - h)) / 2h` | loss = w², w = 3, h = 0.01: slope **6** |
| [One step of learning](@optimiser) | new w = `w - learning rate × slope` | 0.50 - 0.1 × 2 = **0.30** |
| [A learning rate that fades](@learning-rate) | cosine: `rate × (1 + cos(π × part done)) / 2` | after 75% of the steps: **15%** of the rate is left |
| [How many steps in one pass?](@tuning-settings) | rows / (batch × accumulation) | 2,000 rows, batch 4, accumulation 4: **125** steps |
| [How much work is a training run?](@training-bill) | about `6 × weights × tokens` sums | SmolLM3: 6 × 3 billion × 11.2 trillion = **2.0 × 10²³** |
| [How many GPU-hours?](@training-bill) | GPUs × days × 24 | SmolLM3, 384 GPUs for 24 days: **221,184** |
| [What did the machines cost?](@training-bill) | GPU-hours × price | at $2 an hour: about **$442,000** |
| [How much text for each weight?](@scaling-laws) | tokens / weights | Llama 3.1 405B, 15 trillion tokens: **37** |

The 6 is a rule of thumb: 2 sums for each weight on the way forward, 4 on the way back. The same SmolLM3 numbers say that its H100s reached about 26% of their FP16 peak. For a model with experts, use the weights that work per token.

## Fine-tuning

| Question | Sum | Worked number |
|---|---|---|
| [Memory to train every weight](@full-tuning) | 16 bytes a weight in FP32 with AdamW: weight, slope, two memories | Minnow: 217,664 × 16 = **3.5 MB** |
| [The same in 16 bits](@full-tuning) | 8 bytes a weight, if all four are kept in 16 bits | Qwen3-8B, 8.19 billion: **66 GB** |
| [How many weights does LoRA train?](@lora-idea) | for each layer it touches: `r × (numbers in + numbers out)` | Minnow, r = 4, queries and values: **3,584**, or 1.6% |
| [LoRA on a real model](@lora-idea) | the same sum | Qwen3-8B, r = 16, queries and values: **7.7 million**, or 0.09% |
| [What is added to the weights?](@merge-export) | `W + (alpha / r) × B × A` | alpha 8, r 4: B × A counts **2** times |
| [Memory of the frozen part in QLoRA](@qlora) | half a byte a weight | 8.19 billion: **4.1 GB**, and about 6 GB when the token tables stay in 16 bits, as the library leaves them |
| [Is the better answer preferred?](@preference) | DPO loss = `-ln(sigmoid(beta × (gain on chosen - gain on rejected)))` | beta 0.1, gains +2 and -3: **0.474** |
| [How sure is a test score?](@judge-tuning) | ± `1.96 × √(p × (1 - p) / n)` | 40 of 50 right: 80% **± 11** points |

"Gain" is how much more likely the tuned model finds an answer than the model before tuning, as a difference of logarithms. Training also needs room for the numbers of the text itself, which grows with batch and length.

## Size and speed

| Question | Sum | Worked number |
|---|---|---|
| [How large are the weights?](@number-formats) | weights × bits / 8 | Qwen3-8B in 16 bits: **16.4 GB**, in 4 bits: **4.1 GB** |
| [Round a weight to fewer bits](@fewer-bits) | step = largest / (2^(bits - 1) - 1) | largest 0.7, 4 bits: step 0.1, so 0.234 becomes **0.2** |
| [Cache for one token](@cache-size) | 2 × layers × shared heads × head width × bytes | Qwen3-8B: 2 × 36 × 8 × 128 × 2 = **147,456 bytes** |
| [Cache for one person](@cache-size) | cache for one token × tokens | 8,192 tokens: **1.21 GB** |
| [Cache with MLA](@shared-heads) | layers × (latent + position numbers) × bytes | DeepSeek-V3: 61 × (512 + 64) × 2 = **70,272 bytes** a token |
| [Does it fit?](@will-it-fit) | weights + cache of all people + working room (8% of the weights, at least 1 GB) | Qwen3-8B in 8 bits, 10 people: 8.2 + 12.1 + 1 = **21.3 GB** |
| [How many people fit?](@will-it-fit) | (memory - weights - working room) / cache of one person | Qwen3-8B in 16 bits on 80 GB: (80 - 16.4 - 1.3) / 1.21 = **51** |
| [Fastest writing for one person](@speed-limit) | bandwidth / bytes read for a token | 70B in 4 bits on H100 SXM: 3,350 / 35 = **96** tokens a second |
| [The same with experts](@speed-limit) | use only the weights that work per token | gpt-oss-120b, 5.1 billion in 4 bits: **1,314** at the very best |
| [Fastest reading of a prompt](@two-phases) | 2 × weights × tokens / compute | Qwen3-8B, 2,000 tokens, H100 SXM at FP16: **33** milliseconds |
| [How long until the answer is done?](@latency-words) | first token + (tokens - 1) × time for each | 0.3 + 499 × 0.02 = **10.3** seconds |
| [What does a small helper model save?](@speculative) | tokens for each run of the large model = (1 - a^(k + 1)) / (1 - a) | 4 guesses, each right with a = 0.8: **3.4** tokens |

Both speeds are ceilings. The 8% for working room is a rule of thumb, and a server that keeps some memory free holds fewer people. The last sum supposes that each guess is right with the same chance.

## Many people, many machines

| Question | Sum | Worked number |
|---|---|---|
| [How many requests are open at once?](@load-test) | arrivals a second × seconds each one stays | 4 × 10 = **40** |
| [Weights on each GPU](@big-one-server) | weights / GPUs | 70B in 16 bits on 4 GPUs: **35 GB** each |
| [How long does loading take?](@serverless) | size / speed of the disk | 140 GB at 2 GB a second: **70** seconds |
| [Network speed in bytes](@links) | bits / 8 | 400 Gb/s = **50 GB/s** |

## Money

| Question | Sum | Worked number |
|---|---|---|
| [Cost of a million tokens on your GPU](@gpu-bill) | price an hour / (tokens a second × 3,600) × 1,000,000 | $4.50 an hour, 2,500 a second: **$0.50** |
| [The same when it is not always busy](@gpu-bill) | divide by the busy share | busy 30% of the day: **$1.67** |
| [How many GPUs?](@autoscale) | tokens a day / (tokens a second × 86,400 × busy share), rounded up | 20 million a day, 2,500 a second, busy 30%: 0.31, so **1** |
| [Bill of an API](@api-rent-own) | tokens in × price in + tokens out × price out | 2,000 in at $0.10 and 500 out at $0.50 a million: $0.00045, so 100,000 requests cost **$45** |
| [When does renting beat the API?](@api-rent-own) | GPU price a day / API price of a million | $108 / $0.60 = **180** million tokens a day |
| [When does buying beat renting?](@api-rent-own) | price of the card / (rent an hour - electricity an hour) | $1,999 / ($1.39 - $0.06) = about **1,500** hours of use |
| [A GPU that was forgotten](@gpu-bill) | price an hour × hours | $4.39 for 30 days: **$3,161** |
| [Tax on top](@providers-india) | price × 1.18 for 18% GST | ₹379.05 becomes **₹447.28** |

Renting beats the API only if the GPU can really write that many tokens. At 5,000 a second, one GPU can do at most 432 million a day. The sum for buying uses the launch price of an RTX 5090, its rent at Runpod, and an assumed 10 cents for a kilowatt-hour. It leaves out the rest of the computer, and the card may cost more in your shop.

## The most useful ones in Python

Change the numbers in the last lines and run it again.

```python run file=sums.py
def weights_gb(billions, bits):
    return billions * bits / 8

def cache_gb(layers, heads, width, tokens, bytes_each=2):
    return 2 * layers * heads * width * bytes_each * tokens / 1e9

def fastest(bandwidth_gb, read_gb):
    return bandwidth_gb / read_gb

def cost_per_million(price_hour, tokens_second, busy=1.0):
    return price_hour / (tokens_second * 3600 * busy) * 1e6

w = weights_gb(8.19, 16)                 # Qwen3-8B in 16 bits
c = cache_gb(36, 8, 128, 8192)           # its cache for one person
print(f"weights {w:.1f} GB, cache {c:.2f} GB")
print(f"people on 80 GB: {int((80 - 1.08 * w) / c)}")
print(f"ceiling on H100 SXM: {fastest(3350, w):.0f} tokens a second")
print(f"a million tokens: ${cost_per_million(4.50, 2500, 0.3):.2f}")
```

The [calculators](@calculators) do the same without code.
