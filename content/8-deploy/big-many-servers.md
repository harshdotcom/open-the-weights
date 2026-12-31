---
title: When one server is too small
lead: "Size a model with 2.8 trillion weights by hand, cut it over two servers, and see how little has to travel between them."
docs: Parallelism and scaling, vLLM 0.36 | https://raw.githubusercontent.com/vllm-project/vllm/v0.36.0/docs/serving/parallelism_scaling.md; Expert parallel deployment, vLLM 0.36 | https://raw.githubusercontent.com/vllm-project/vllm/v0.36.0/docs/serving/expert_parallel_deployment.md; vLLM recipe for Kimi K3 | https://raw.githubusercontent.com/vllm-project/recipes/main/models/moonshotai/Kimi-K3.yaml
---
::: strip
```fig h=250 alt="Bars to scale: a model file of 1,560 GB is longer than one server of 1,440 GB and shorter than two servers of 2,880 GB."
t(180, 26, 'Kimi K3.1 Pro, in 4-bit', {b:true});
stack(16, 44, 328, 40, [['the model, 1,560 GB', 1560, 'pos']], {total:3000});
t(16, 118, 'one server, 8 x B200', {a:'start', size:14}); stack(16, 126, 328, 34, [['1,440 GB', 1440, 'neg']], {total:3000});
t(16, 192, 'two servers', {a:'start', size:14}); stack(16, 200, 328, 34, [['1,440 GB', 1440, 'neg'], ['1,440 GB', 1440, 'neg']], {total:3000});
line(186.6, 40, 186.6, 238, {c:'hot', dash:true});
```
Drawn to scale. One server with eight B200 cannot even hold the weights.

```fig h=250 alt="Two servers. The first holds blocks 1 to 47, the second blocks 48 to 93. One thin arrow goes between them."
t(180, 26, 'cut between two blocks', {b:true});
rack(18, 52, 130, 2, {gpus:4, sh:62}); rack(212, 52, 130, 2, {gpus:4, sh:62});
t(83, 208, 'blocks 1 to 47', {size:14}); t(277, 208, 'blocks 48 to 93', {size:14});
arrow([150, 118], [210, 118], {c:'hot', sw:2.5}); t(180, 100, '14 KB', {size:14, c:'hot'}); t(180, 240, 'one list of numbers per token', {size:13.5, c:'soft'});
```
Cut the model between two blocks and only one list of numbers per token has to cross.
:::

## Size it by hand

The newest Kimi, [K3.1 Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro), has 2.8 trillion weights and its 4-bit file is 1.56 TB (read on 31 December 2026). A server is usually sold with eight GPUs. Take 90% of the memory for the model, as the [vLLM recipe](https://raw.githubusercontent.com/vllm-project/recipes/main/models/moonshotai/Kimi-K3.yaml) for Kimi K3 does on two servers, and see what is left for the [cache](@cache-size).

```python run
file = 1560                                   # GB, the 4-bit file
gpus = {"H200": 141, "B200": 180, "B300": 270}
for name, gb in gpus.items():
    for servers in (1, 2):
        room = servers * 8 * gb * 0.9 - file
        left = f"{room:6,.0f} GB left for the cache" if room > 0 else "does not fit"
        print(f"{servers} x 8 {name}: {servers * 8 * gb:5,} GB, {left}")
```

Eight B300 can hold it alone. With B200 you need two servers, and that is the layout the recipe uses: it says the weights do not fit one 8 x B200 machine and splits the layers over a pair. How many tokens the free room holds depends on the attention of the model. Kimi K3 mixes two kinds, so the plain cache formula is not safe here. Start the server and read its line `GPU KV cache size`.

## Two cuts, for two kinds of wire

Inside one server you cut **every matrix** into eight strips ([tensor parallel](@big-one-server)). All GPUs work on the same token and must add up their results twice in every block. Between servers you cut **the list of blocks** in two. This is **pipeline parallel**: server 1 does the first half, then hands its result to server 2.

Do it with Minnow. Two programs, each with half of the blocks, and a pipe as the network cable.

```python run type hl=8-9,22-23
import torch, multiprocessing as mp
from minnow import load, tokenizer

def server_2(wire):
    m = load(); cache = m.empty_cache()
    with torch.no_grad():
        while (x := wire.recv()) is not None:
            for block, c in zip(m.model.layers[2:], cache[2:]):
                x = block(torch.from_numpy(x), c).numpy()
            last = m.model.norm(torch.from_numpy(x)[0, -1])
            wire.send(int((m.model.embed_tokens.weight @ last).argmax()))

if __name__ == "__main__":
    wire, far = mp.Pipe(); mp.Process(target=server_2, args=(far,)).start()
    m, tok = load(), tokenizer(); cache = m.empty_cache()
    ids = new = tok.encode("One morning, Asha").ids
    sent, start = 0, len(ids)
    with torch.no_grad():
        for _ in range(12):                                  # server 1
            x = m.model.embed_tokens(torch.tensor([new]))
            for block, c in zip(m.model.layers[:2], cache[:2]):
                x = block(x, c)
            wire.send(x.numpy()); sent += x.numel() * 4      # over the wire
            new = [wire.recv()]; ids = ids + new
    wire.send(None)
    print(tok.decode(ids))
    print("same as one server:", ids == m.write(ids[:start], 12))
    print("sent:", sent, "bytes, so", 64 * 4, "for each token read")
```

The answer is the same, token for token. Each server keeps the cache of its own blocks, and that cache never travels.

Now count for the large model: 93 blocks, and 7,168 numbers of 2 bytes for each token.

```python run
people, wide, blocks = 128, 7168, 93     # one step that writes for 128 people
once = people * wide * 2 / 1e6
print(f"pipeline: 1 message of {once:.1f} MB")
print(f"tensor:   {2 * blocks} messages, {2 * blocks * once:.0f} MB for each GPU")
for name, gb_s in {"NVLink 5, one way": 900, "InfiniBand NDR": 50}.items():
    print(f"{name:18} pipeline {once / gb_s:6.3f} ms   tensor {2 * blocks * once / gb_s:5.2f} ms")
```

This counts bytes only. Each message also has to start, and 186 starts cost more than one. The result is the rule in the vLLM docs: **tensor parallel size = GPUs in a server, pipeline parallel size = number of servers**.

```sh plain gpu
# on the first server
$ vllm serve <model> --tensor-parallel-size 8 --pipeline-parallel-size 2 \
    --nnodes 2 --node-rank 0 --master-addr <HEAD_NODE_IP>
# on the second server
$ vllm serve <model> --tensor-parallel-size 8 --pipeline-parallel-size 2 \
    --nnodes 2 --node-rank 1 --master-addr <HEAD_NODE_IP> --headless
```

## Two halves must both have work

One question alone is not faster on two halves. While server 2 works, server 1 waits.

::: steps Keep both halves busy
```fig w=560 h=146 alt="One group of people: server 1 and server 2 take turns, each is idle half of the time."
time(10, 20, 530, [['server 1', [[0,1,'pos','A'],[2,3,'pos','A'],[4,5,'pos','A']]], ['server 2', [[1,2,'pos','A'],[3,4,'pos','A'],[5,6,'pos','A']]]], {lw:90, rh:44, end:6});
```
One group of people, A. Each server does nothing half of the time.

```fig w=560 h=146 alt="Two groups A and B: both servers always have work."
time(10, 20, 530, [['server 1', [[0,1,'pos','A'],[1,2,'neg','B'],[2,3,'pos','A'],[3,4,'neg','B'],[4,5,'pos','A'],[5,6,'neg','B']]], ['server 2', [[1,2,'pos','A'],[2,3,'neg','B'],[3,4,'pos','A'],[4,5,'neg','B'],[5,6,'pos','A']]]], {lw:90, rh:44, end:6});
```
With a second group, B, both work all the time. Twice as many people are served, and nobody waits longer.
:::

A pipeline gives more people an answer. It does not give one person a faster one.

## Spread the experts instead

A large [mixture of experts](@experts) offers a third cut: give each GPU some of the experts, and send every token to the GPUs that hold the experts it needs. This is **expert parallel** (`--enable-expert-parallel` in vLLM). Its danger is a popular expert.

```python run
import torch
torch.manual_seed(0)
experts, per_token, gpus, tokens = 896, 16, 16, 4000
for name, spread in ("all equally popular", 0.0), ("some more popular", 1.0):
    liked = (torch.randn(experts) * spread).exp()          # made-up popularity
    chosen = torch.multinomial(liked.expand(tokens, -1), per_token)
    work = torch.bincount(chosen.flatten() // (experts // gpus), minlength=gpus).float()
    print(f"{name:23} busiest GPU has {work.max() / work.mean():.2f} times the average")
```

All GPUs wait for the busiest one. The cure is to store popular experts twice. vLLM ships such a plan for DeepSeek V4.1 Flash on eight GPUs, with 8 extra experts in each layer.

::: note A rack that acts like one server
In an NVL72 rack, 72 GPUs share one NVLink network. GB300 NVL72 has 20 TB of GPU memory ([NVIDIA](https://www.nvidia.com/en-us/data-center/gb300-nvl72.md)), so our 1.56 TB file fills 8% of it. The slow wire between servers is gone, and expert parallel can use many GPUs.
:::

::: trap The model runs, but over the wrong network
Without InfiniBand set up, the program falls back to an ordinary network and still answers, only slowly. The vLLM docs tell you where to look: with `NCCL_DEBUG=TRACE`, the log should say `NET/IB/GDRDMA`. If it says `NET/Socket`, stop and fix it. The same docs warn that traffic between the servers is not encrypted and can be used to run code, so it belongs on a private network.
:::

::: exercise The largest file in our table
Qwen3.8 with 2.4 trillion weights takes [4.89 TB in 16-bit](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B). How many servers with 8 x B200 hold it? And how many in ideal 4-bit?
---
```python run
import math
server = 8 * 180 * 0.9
for name, gb in (("16-bit", 4890), ("4-bit, ideal", 4890 / 4)):
    n = math.ceil(gb / server)
    print(f"{name}: {gb / server:.2f} servers of {server:.0f} GB, so {n}; left {n * server - gb:.0f} GB")
```
In 4-bit one server holds it, with very little room for the cache. For real users you would still take two.
:::

::: quiz You have two servers with eight GPUs each, joined by InfiniBand. How do you cut a model that needs both?
- [ ] Tensor parallel 16
- [x] Tensor parallel 8, pipeline parallel 2
- [ ] Pipeline parallel 16
---
The many small sums of tensor parallel stay on NVLink inside each server. Only one message per step crosses the slower wire.
:::

::: recap
- First weights against memory, then ask what is left for the cache.
- Inside a server cut the matrices. Between servers cut the list of blocks.
- A pipeline serves more people, it does not speed up one answer.
- Experts can be spread too, and popular ones need copies.
:::
