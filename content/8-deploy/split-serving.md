---
title: Read on one GPU, write on another
lead: "A long question can freeze everybody else's answer. Give reading and writing their own GPUs, hand over the cache, and know what this does not buy you."
docs: Disaggregated prefilling, vLLM 0.36 | https://raw.githubusercontent.com/vllm-project/vllm/v0.36.0/docs/features/disagg_prefill.md; DistServe | https://arxiv.org/abs/2401.09670; Mooncake | https://arxiv.org/abs/2407.00079
---
::: strip
```fig h=236 alt="On one shared GPU a long read stops the writing of tokens for a while."
t(180, 26, 'one GPU does both', {b:true});
time(10, 50, 340, [['GPU', [[0,1,'neg'],[1,2,'neg'],[2,3,'neg'],[3,8,'pos','read'],[8,9,'neg'],[9,10,'neg'],[10,11,'neg']]]], {lw:58, rh:58, end:11});
arrow([147, 174], [147, 118], {c:'hot'}); t(200, 192, 'a long question arrives:', {size:14, c:'hot'}); t(200, 212, 'every answer stops', {size:14, c:'hot'});
```
Cold: one more token for everybody. Warm: a new, long question is read. Until that is done, all other answers stand still.

```fig h=236 alt="With two GPUs one reads and the other keeps writing without a gap; the cache is handed over."
t(180, 26, 'one reads, one writes', {b:true});
const X = time(10, 50, 340, [['GPU 1', [[3,8,'pos','read']]], ['GPU 2', [[0,1,'neg'],[1,2,'neg'],[2,3,'neg'],[3,4,'neg'],[4,5,'neg'],[5,6,'neg'],[6,7,'neg'],[7,8,'neg'],[8,9,'neg'],[9,10,'neg'],[10,11,'neg']]]], {lw:58, rh:58, end:11}).X;
arrow([X(8) - 3, 92], [X(8.6), 116], {c:'hot', sw:2.5}); t(200, 208, 'the cache moves over', {size:14, c:'hot'});
```
Now the answers flow on. The price is a second GPU and a cache that has to travel.
:::

## Two jobs with different needs

[Reading and writing](@two-phases) put a GPU under different stress. Reading a prompt is limited by calculation, writing by memory speed. On a shared GPU they get in each other's way. Suppose one step of writing takes 20 ms and reading a long prompt takes 600 ms.

```python run
write, read = 20, 600                               # ms, made up for this sum

def longest_gap(pieces):
    return write + read / pieces                    # one piece fits between two tokens

for pieces in (1, 4, 15):
    print(f"read in {pieces:2} pieces: the others wait {longest_gap(pieces):4.0f} ms,"
          f" the new one {pieces * longest_gap(pieces):4.0f} ms")
print(f"read on its own GPU: the others wait {write:4} ms, the new one {read:4} ms + move")
```

Cutting the prompt into pieces is called **chunked prefill**. vLLM does it by default, and a small service rarely needs more (our judgement). Smaller pieces give a smoother stream, but the new question waits longer. The full split ends that trade: it is called **prefill/decode disaggregation**.

## Hand over a cache

What travels is the [KV cache](@kv-cache) of the prompt. Do it with two copies of Minnow. The first only reads. It packs its cache into bytes. The second has never seen the question and writes the answer.

```python run type hl=8,12-13
import torch
from safetensors.torch import save, load as unpack
from finetune import chat
from minnow import load, tokenizer

tok, reader, writer = tokenizer(), load("minnow-chat"), load("minnow-chat")
ids = chat(tok, "What does Kabir like to eat?")
with torch.no_grad():
    cache = reader.empty_cache()                                       # GPU 1 reads
    first = int(reader(torch.tensor([ids]), cache)[0, -1].argmax())
    parcel = save({f"{i}.{j}": t.contiguous() for i, c in enumerate(cache)
                   for j, t in enumerate(c)})
    got = unpack(parcel)                                               # GPU 2 writes
    cache = [[got[f"{i}.0"], got[f"{i}.1"]] for i in range(4)]
    out, t = [], first
    while t != 0:
        out.append(t)
        t = int(writer(torch.tensor([[t]]), cache)[0, -1].argmax())
print("answer:", tok.decode(out))
print(f"{len(ids)} tokens read, a parcel of {len(parcel):,} bytes")
```

For a real model the parcel is large. Qwen3 8B keeps 36 blocks x 2 lists x 8 heads x 128 numbers x 2 bytes for each token.

```python run
per_token = 36 * 2 * 8 * 128 * 2
parcel = 20_000 * per_token / 1e9
print(f"{per_token / 1000:.0f} KB a token, {parcel:.2f} GB for a prompt of 20,000 tokens")
for wire, gb_s in [("NVLink 5, one way", 900), ("PCIe 5 x16, one way", 64),
                   ("InfiniBand NDR", 50), ("10 Gb network", 1.25)]:
    print(f"{wire:20} {parcel / gb_s * 1000:7,.0f} ms")
```

On a fast wire the move hardly shows. On an ordinary office network it can take longer than reading the prompt again. [Links](@links) decide whether splitting is possible at all.

## What it buys, and what it does not

The vLLM docs give two reasons: tune the first word and the stream separately, and remove the worst gaps in the stream. Then they add, with the "not" in capitals, that it does **not** improve throughput.

Research papers report large gains. Both are true, because they count different things.

| Source | What it counts | Result |
|---|---|---|
| vLLM docs | tokens for each second and GPU | no gain |
| [DistServe](https://arxiv.org/abs/2401.09670) | requests that meet a time limit | up to 7.4 times more |
| [Splitwise](https://arxiv.org/abs/2311.18677v2) | whole cluster with chosen machines | 1.4 times the throughput at 20% lower cost |
| [Mooncake](https://arxiv.org/abs/2407.00079) | the Kimi service under real load | 75% more requests |

If you have promised a time limit, a GPU that is often too late is worth little. Then splitting helps. If you only need many tokens, for example overnight, it does not.

::: case DeepSeek V4.1 Flash on one rack
The [vLLM recipe](https://raw.githubusercontent.com/vllm-project/recipes/main/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml) for GB300 machines uses 4 GPUs to read and 16 GPUs to write. The two groups can have different sizes and different settings, and that is the real freedom of a split. Long documents with short answers would need the opposite.
:::

## A store for caches

Once a cache can travel, it can also be kept. A **KV store** moves old caches from the GPU to normal memory, then to a disk, and lets every server fetch them. When a person comes back to a long chat, the server loads the cache and does not read the chat again. Tools with this job: Mooncake and LMCache, which vLLM connects to, and [NVIDIA Dynamo](https://raw.githubusercontent.com/ai-dynamo/dynamo/main/README.md) above the engines.

::: trap Splitting a small service
Each half needs at least one GPU, a fast wire, a router in front, and people who understand it. vLLM still marks the feature as experimental. The Dynamo page itself says that one model on one GPU does not need it. Turn on prefix caching, check the piece size (`--max-num-batched-tokens`), and measure the gaps first.
:::

::: exercise Is it worth moving?
A shared store returns caches at 5 GB a second. Your GPU reads prompts at 10,000 tokens a second. For Qwen3 8B, is it faster to load 20,000 tokens or to read them again? At which store speed are both equal?
---
```python run
per_token, tokens = 147_456, 20_000
print(f"load: {tokens * per_token / 5e9:.2f} s, read again: {tokens / 10_000:.2f} s")
print(f"equal at {10_000 * per_token / 1e9:.2f} GB a second")
```
Loading wins, and it also leaves the GPU free for others. The length of the prompt cancels out: only the two speeds matter.
:::

::: quiz Your users complain that the text stops for half a second now and then, while the average speed is fine. What do you try first?
- [ ] Split reading and writing over two groups of GPUs
- [x] Read long prompts in smaller pieces
- [ ] Buy GPUs with more memory
---
The pauses are long prompts of other people. Smaller pieces cost one setting. Splitting is the next step, if the smaller pieces make the first word too slow.
:::

::: recap
- A long prompt stops the stream of everybody on the same GPU.
- Chunked prefill softens this, a split removes it.
- The cache of the prompt has to travel, so the wire decides.
- It buys steady answers within a time limit, not more tokens for each GPU.
:::
