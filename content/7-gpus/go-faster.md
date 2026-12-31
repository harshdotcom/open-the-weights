---
title: Get more out of the same GPU
lead: "How do you use a GPU well? Stop the waiting, fill the batches, use the fast kernels, use fewer bits. In that order, with a measurement after each."
docs: PyTorch performance tuning guide | https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html; vLLM, optimisation and tuning | https://docs.vllm.ai/en/stable/configuration/optimization/
---
::: strip
```fig h=270 alt="Five stairs: stop waiting, fill the batch, fast kernels, fewer bits, more GPUs."
const L = [['1  stop the waiting', 'hot'], ['2  fill the batch', 'pos'], ['3  use fast kernels', 'pos'], ['4  fewer bits', 'neg'], ['5  more GPUs', 'card']];
L.forEach(([s, c], i) => box(16 + i * 32, 206 - i * 40, 200, 34, s, {fill:c, size:15}));
t(344, 34, 'costs money', {a:'end', size:13, c:'soft'}); t(16, 262, 'free, so begin here', {a:'start', size:13, c:'soft'});
```
Climb from the bottom. More GPUs are the last stair, because two badly used GPUs only waste twice as much.

```fig h=270 alt="A batch of texts of different length has many empty places. Sorted by length, it has almost none."
t(180, 24, 'mixed lengths', {b:true}); t(180, 150, 'similar lengths together', {b:true});
const row = (y, n, w) => { for (let j = 0; j < w; j++) heat(j < n ? 1 : -.12, 1, 40 + j * 20, y, 20, 18); };
[14, 5, 6, 4].forEach((n, i) => row(36 + i * 20, n, 14)); [6, 5, 5, 4].forEach((n, i) => row(162 + i * 20, n, 6));
t(180, 260, 'the empty squares are paid for too', {size:13, c:'soft'});
```
All texts in a batch are filled up to the longest one. Texts of similar length waste much less.
:::

## The short answer

Better use of a GPU means more useful tokens in each paid hour. Here is the whole list, in the order in which I would try it.

| Step | When you train | When you serve |
|---|---|---|
| 1. Stop the waiting | Loader workers, `pin_memory`, data cut into tokens before you start | Let the server queue requests; do not call it one by one |
| 2. Fill the batch | Larger batch, texts of similar length, [accumulation](@save-memory) if memory is short | [Continuous batching](@continuous-batching) and [prefix caching](@paged-cache) |
| 3. Fast kernels | `torch.compile`, built-in attention, TF32, fused AdamW | The server has them already: [vLLM or SGLang](@one-gpu) |
| 4. Fewer bits | BF16 | FP8, or 4 bits if your [own test](@own-test) stays good; [speculative decoding](@speculative) when few people ask |
| 5. More GPUs | [Data parallel, then sharded](@many-gpu-training) | A second copy of the model; [split it](@big-one-server) only if it does not fit |
| 6. Do not pay for nothing | Stop the machine when the run ends | [Scale to zero](@serverless), or [share the GPU](@share-gpu) |

Before step 1, [measure](@gpu-util). After each step, measure again.

## How far one computer can go

This run uses Minnow and one processor core. It is the same model, the same weights and the same machine three times. Only the program changes.

```python run vary type
import time, torch
from minnow import load, tokenizer

m, tok = load(), tokenizer()
start = tok.encode("One morning, Asha").ids
N = 60

def write(people, cached):
    ids = torch.tensor([start] * people)
    new, cache, t0 = ids, m.empty_cache() if cached else None, time.time()
    with torch.no_grad():
        for _ in range(N):
            nxt = m(new if cached else ids, cache)[:, -1].argmax(-1, keepdim=True)
            ids, new = torch.cat([ids, nxt], 1), nxt
    return people * N / (time.time() - t0)

for name, people, cached in [("no cache, 1 person", 1, False),
                             ("cache, 1 person", 1, True),
                             ("cache, 32 people", 32, True)]:
    print(f"{name:20} {write(people, cached):6.0f} tokens/s")
```

No new hardware, and many times the output. On a GPU the batch matters even more, because one short text cannot fill thousands of small workers.

## Throw away the padding

A batch is a rectangle. Short texts are filled up with [padding](@batching), and the GPU calculates it like real text. How much is that? Take Minnow's data: 1,600 stories and 800 short questions with answers, in batches of 16.

```python run
import random
from corpus import stories, questions
from minnow import tokenizer

tok = tokenizer()
texts = stories(1600) + [q + a for q, a in questions() * 5][:800]
sizes = [len(tok.encode(t).ids) for t in texts]
random.Random(0).shuffle(sizes)

def wasted(sizes, n=16):
    groups = [sizes[i:i + n] for i in range(0, len(sizes), n)]
    return 1 - sum(sizes) / sum(max(g) * len(g) for g in groups)

print(f"mixed at random   {wasted(sizes):5.1%} is padding")
print(f"sorted by length  {wasted(sorted(sizes)):5.1%} is padding")
```

With random groups, about a third of the work is thrown away. In practice, sort within large groups of a few thousand texts and mix the batches afterwards, so that the model does not see all the short texts first. Another way is **packing**: several short texts in one row (see [settings](@tuning-settings)).

## The settings for training

These lines are from PyTorch's own tuning guide and its documentation. Each does one thing.

```python plain gpu
torch.set_float32_matmul_precision("high")        # TF32: tensor cores for FP32
model = torch.compile(model.cuda())               # joins small steps
opt = torch.optim.AdamW(model.parameters(), lr=2e-5, fused=True)
loader = DataLoader(data, batch_size=16, num_workers=4, pin_memory=True)

for step, (x, y) in enumerate(loader):
    x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = loss_of(model, x, y)               # uses the built-in attention
    loss.backward()
    opt.step()
    opt.zero_grad()
    if step % 50 == 0:
        print(step, loss.item())                  # waits for the GPU
```

The guide has two more tips that cost nothing. Keep sizes at multiples of 8, for example the vocabulary. And switch off debugging tools such as anomaly detection when the program works.

## The settings for serving

A good server does steps 2 and 3 by itself. In vLLM 0.36, continuous batching is how it works, and prefix caching is on by default. It also takes the memory that is free for its cache, so the old advice to set `--gpu-memory-utilization 0.9` is out of date on NVIDIA and AMD cards. What is left for you:

- `--max-model-len`: lower it if nobody sends long texts. Then more people fit.
- `--max-num-batched-tokens`: vLLM's guide recommends more than 8192 if total output matters most, and a small value such as 2048 if the stream must be smooth.
- A model in FP8 in place of BF16: half the bytes to read for each token.
- One [adapter](@serve-adapters) for each customer in place of one full model for each.

::: trap Making the fast part faster
If the loader takes 60% of the time and you make the calculation three times as fast, the whole program runs only 1.36 times as fast (0.6 + 0.4 / 3 = 0.73 of the time). This is why the list begins with waiting, and why you [look for the slow part](@find-bottleneck) first.
:::

::: exercise What is each change worth?
A step takes 100 ms: 40 loading, 45 matrix products, 15 the rest. Compute the speed-up of (a) loading ahead, so that loading costs nothing, (b) matrix products twice as fast, (c) both.
---
```python run
load, mats, rest = 40, 45, 15
old = load + mats + rest
for name, new in [("a", mats + rest), ("b", load + mats / 2 + rest),
                  ("c", mats / 2 + rest)]:
    print(name, f"{new:5.1f} ms, {old / new:.2f} times as fast")
```
The second change is worth much more after the first one is done. Speed-ups multiply once the waiting is gone.
:::

::: quiz One rented GPU answers one person at a time, at 60 tokens a second. Which change most likely gives the largest total output?
- [x] Let many people share the batch
- [ ] Rent a second GPU of the same kind
- [ ] Buy a faster processor
---
A second GPU gives at most twice as much. For one person, each reading of the weights produces one token. With 32 people it produces 32, as long as their caches fit in memory.
:::

::: recap
- Order: stop waiting, fill the batch, fast kernels, fewer bits, more GPUs, and nothing left running.
- Padding is real work that is thrown away. Group similar lengths.
- A good server does batching, caching and fast attention for you.
- Improve the slowest part first. After that, gains multiply.
:::
