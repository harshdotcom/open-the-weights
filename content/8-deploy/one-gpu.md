---
title: One GPU, many users, with vLLM
lead: "Rent one GPU, start a real model server with one command, read the line in its log that tells you how many people fit, and send the first question safely."
docs: vLLM, quickstart | https://raw.githubusercontent.com/vllm-project/vllm/v0.36.0/docs/getting_started/quickstart.md; vLLM, optimisation and memory | https://raw.githubusercontent.com/vllm-project/vllm/v0.36.0/docs/configuration/optimization.md; vLLM, troubleshooting | https://raw.githubusercontent.com/vllm-project/vllm/v0.36.0/docs/usage/troubleshooting.md
---
::: strip
```fig h=240 alt="Many users send questions to one GPU, which holds one copy of the weights and a small cache for each user."
for (let i = 0; i < 5; i++) { dot(34, 52 + i * 34, 9, 'sand'); arrow([48, 52 + i * 34], [118, 98 + i * 11], {c:'sand'}); }
box(122, 40, 206, 160, '', {}); box(134, 54, 90, 132, 'weights', {fill:'neg', b:true, sub:'one copy'}); for (let i = 0; i < 5; i++) box(236, 54 + i * 27, 80, 22, 'cache ' + (i + 1), {fill:'pos', size:13});
t(225, 224, 'one GPU', {c:'soft'});
```
The weights are there once, for everybody. Each conversation brings its own cache. So the free memory decides how many people fit.

```fig h=240 alt="Qwen3-8B on a 24 GB card: with 16-bit weights 5 users of 8,192 tokens fit, with 8-bit weights 11."
t(180, 26, 'Qwen3-8B on 24 GB', {b:true});
t(20, 60, '16-bit weights', {a:'start', size:14}); stack(20, 68, 320, 36, [['16.4', 16.4, 'neg'], ['', 1.5, 'soft'], ['6.1', 6.1, 'pos']], {total:24}); t(340, 60, '5 users', {a:'end', size:14, c:'pos'});
t(20, 138, '8-bit weights', {a:'start', size:14}); stack(20, 146, 320, 36, [['8.2', 8.2, 'neg'], ['', 1.5, 'soft'], ['14.3', 14.3, 'pos']], {total:24}); t(340, 138, '11 users', {a:'end', size:14, c:'pos'});
t(100, 212, 'weights', {c:'neg', size:14}); t(270, 212, 'room for caches', {c:'pos', size:14});
```
Smaller weights are not only faster. They make room for more than twice as many conversations.
:::

## Why another program

[llama.cpp](@laptop) runs on any machine and is mostly used by one person or a few. **vLLM** is made for one thing: many questions at the same time on a server GPU. It brings [continuous batching](@continuous-batching), the [paged cache](@paged-cache) and quick kernels, ready to use. **SGLang** is a second engine of the same kind. Both speak the same form as [your own server](@model-server).

You need a machine with Linux and a GPU, as in [your first rental](@rent-first-gpu). The commands of this page were read on 31 December 2026, for vLLM 0.36.0.

## Do the sum first

Before you pay for an hour, check on paper that it works. Qwen3-8B has 8.19 billion weights, 36 blocks and 8 key-value heads of 128 numbers.

```python run type
card = 24.0                                  # GB, for example an L4
other = 1.5                                  # GB for the engine, a guess
per_token = 36 * 2 * 8 * 128 * 2             # bytes in the KV cache

for name, bytes_each in (("16-bit", 2), ("8-bit", 1)):
    weights = 8.19 * bytes_each
    room = card - weights - other
    tokens = room * 1e9 / per_token
    print(f"{name:6} weights {weights:4.1f} GB, room {room:4.1f} GB, "
          f"{tokens:7,.0f} tokens, {tokens / 8192:4.1f} users of 8,192")
```

Plan with the memory you really get. AWS lists its L4 machines with 22 GiB, which is 23.6 GB.

## Start it

```sh plain gpu
$ uv pip install vllm --torch-backend=auto
$ export VLLM_API_KEY=$(openssl rand -hex 24)
$ vllm serve Qwen/Qwen3-8B --host 127.0.0.1 --max-model-len 8192
```

The first start takes minutes: the files are downloaded, then loaded, then the engine prepares itself. Watch the log for a line of this form (broken in two here):

```text
GPU KV cache size: 41,504 tokens,
  Maximum concurrency for 8,192 tokens per request: 5.07x
```

The numbers here are from our sum, yours will differ a little. This is the most useful line of all. The first number is what you computed. The second says how many people fit **if each one uses the full length**. Short chats use less, so more fit.

::: steps What fills the card while vLLM starts
```fig h=170 alt="An empty card of 24 GB."
t(180, 34, 'before', {b:true}); stack(20, 60, 320, 44, [], {total:24}); t(180, 148, '24 GB free', {c:'soft'});
```
The card is empty. The weights come from the disk or the network.
```fig h=170 alt="The weights take 16.4 GB."
t(180, 34, 'weights', {b:true}); stack(20, 60, 320, 44, [['16.4 GB', 16.4, 'neg']], {total:24}); t(180, 148, 'one copy, never changes', {c:'soft'});
```
The weights go in first. If they do not fit, it ends here with "out of memory".
```fig h=170 alt="The engine warms up and takes about 1.5 GB more."
t(180, 34, 'warm-up', {b:true}); stack(20, 60, 320, 44, [['16.4 GB', 16.4, 'neg'], ['1.5', 1.5, 'soft']], {total:24}); t(180, 148, 'the engine tries some batches', {c:'soft'});
```
vLLM runs some practice batches and measures how much working memory they need.
```fig h=170 alt="All memory that is left becomes room for KV caches, 6.1 GB."
t(180, 34, 'all the rest is cache', {b:true}); stack(20, 60, 320, 44, [['16.4 GB', 16.4, 'neg'], ['1.5', 1.5, 'soft'], ['6.1 GB', 6.1, 'pos']], {total:24}); t(180, 148, 'room for 41,504 tokens', {c:'pos'});
```
What is left becomes the KV cache. So a GPU with vLLM looks full at once, even without a single user. That is normal.
:::

## The first question

The server listens only inside its own machine, because of `--host 127.0.0.1`. From your laptop, open a private tunnel with SSH and ask:

```sh plain gpu
$ ssh -N -L 8000:127.0.0.1:8000 user@your-server
$ curl http://localhost:8000/v1/models -H "Authorization: Bearer $VLLM_API_KEY"
```

```python plain gpu
import os
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1",
                api_key=os.environ["VLLM_API_KEY"])
stream = client.chat.completions.create(
    model="Qwen/Qwen3-8B", stream=True, max_tokens=300,
    messages=[{"role": "user", "content": "Why is the sky blue?"}])
for part in stream:
    if part.choices:
        print(part.choices[0].delta.content or "", end="", flush=True)
```

The laptop needs the same key in its own `VLLM_API_KEY`.

## The switches that matter

Start with none of them, then change one at a time and [measure](@load-test).

| Switch | What it does | When to touch it |
|---|---|---|
| `--max-model-len` | longest conversation, question and answer together | almost always: set what your users really need |
| `--quantization fp8_per_tensor` | rounds the weights to FP8 while loading | the card is too small, and it knows FP8 (Hopper, Ada or newer) |
| `--max-num-seqs` | most requests in one pass | each answer becomes too slow, or requests are thrown out for lack of cache |
| `--max-num-batched-tokens` | most tokens in one pass | small: a smooth stream; large: a quicker first word and more throughput |
| `--gpu-memory-utilization` | share of the card vLLM may use | only if something else uses the same GPU |

[Prefix caching](@paged-cache) is on already. Many guides still say "set the memory share to 0.9". That is old: on NVIDIA and AMD it is 1.0 now, and vLLM measures for itself what is safe.

SGLang starts in the same way, and its default door in the docs is 30000:

```sh plain gpu
$ uv pip install --prerelease=allow sglang
$ sglang serve Qwen/Qwen3-8B --host 127.0.0.1 --port 30000
```

::: trap "24.0 GiB KV cache is needed"
vLLM refuses to start when not even one conversation of the full length fits. Its docs show the message: "To serve at least one request with the model's max seq len (131072), (24.0 GiB KV cache is needed, which is larger than the available KV cache memory (12.52 GiB) ..." The weights did fit. The model only promises a longer window than your card can hold. Set `--max-model-len` to what you need, or to `auto`, and vLLM takes the longest that fits.
:::

::: exercise Twenty people on one card
A team of 20 wants Qwen3-8B with 16-bit weights and conversations of up to 8,192 tokens, all at the same time. How much memory is needed? Which card would you take: 24, 32 or 48 GB?
---
```python run
per_token = 36 * 2 * 8 * 128 * 2
cache = 20 * 8192 * per_token / 1e9
print(f"weights 16.4 + engine 1.5 + cache {cache:.1f} "
      f"= {16.4 + 1.5 + cache:.1f} GB")
print(f"with 8-bit weights: {8.2 + 1.5 + cache:.1f} GB")
```
48 GB for the worst case, with either form. In real life, 20 people rarely press Enter in the same second with full windows. With 8-bit weights a 32 GB card would often be enough, and the others wait in the queue for a moment. Test it with real questions before you decide.
:::

::: quiz `nvidia-smi` shows 23 of 24 GB used, but nobody is asking anything. What is happening?
- [ ] A memory leak, restart the server every night
- [x] vLLM took the free memory at the start and keeps it as room for caches
- [ ] The model was loaded twice
---
The room is reserved, not filled. To see how full it really is, look at `vllm:kv_cache_usage_perc` in the [metrics](@watch).
:::

::: recap
- vLLM and SGLang serve many people from one copy of the weights. One command starts them.
- Users that fit = (card - weights - engine) / (cache for each token x length).
- The log line "GPU KV cache size" checks your sum.
- Set the longest conversation yourself, keep the door on 127.0.0.1, use a key and a tunnel for the first test.
:::
