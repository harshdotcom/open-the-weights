---
title: One GPU, several programs
lead: "A small job on a large GPU leaves most of it empty. You can take turns, run together, or cut the chip into real pieces. Often one shared server is better than all three."
docs: Multi-Instance GPU user guide | https://docs.nvidia.com/datacenter/tesla/mig-user-guide/latest/getting-started-with-mig.html; Sharing GPUs in Kubernetes | https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/gpu-sharing.html
---
::: strip
```fig h=250 alt="Time slicing: three programs use the whole chip one after the other."
t(180, 26, 'time slicing: take turns', {b:true});
const c = ['pos', 'neg', 'sand'];
for (let k = 0; k < 9; k++) box(27 + k * 34, 52, 32, 112, 'ABC'[k % 3], {fill:c[k % 3], r:3});
arrow([27, 184], [333, 184], {}); t(333, 204, 'time', {a:'end', size:13, c:'soft'});
t(180, 236, 'each one has the whole chip, for a moment', {size:14, c:'soft'});
```
Three programs, A, B and C. Each waits while the others have their turn.

```fig h=250 alt="MPS: the cores of three programs are mixed on one chip at the same moment."
t(180, 26, 'MPS: run together', {b:true});
const c = ['pos', 'neg', 'sand'];
for (let r = 0; r < 5; r++) for (let k = 0; k < 13; k++) box(24 + k * 24, 54 + r * 24, 20, 20, '', {fill:c[(k * 5 + r * 7) % 3], r:3});
t(180, 206, 'same moment, mixed on one chip', {size:14, c:'soft'}); t(180, 236, 'they share the speed of the memory', {size:14, c:'neg'});
```
All three run at the same moment and fill the gaps that the others leave.

```fig h=250 alt="MIG: the chip and its memory are cut into three separate pieces of 40, 20 and 20 gigabytes."
t(180, 26, 'MIG: cut into pieces', {b:true});
[['A', '3 parts', 40, 'pos'], ['B', '2 parts', 20, 'neg'], ['C', '2 parts', 20, 'sand']].reduce((x, [n, p, gb, c]) => { const w = gb * 3.9; box(x, 54, w - 8, 78, n, {fill:c, sub:p}); box(x, 138, w - 8, 34, gb + ' GB', {size:14}); return x + w; }, 28);
t(180, 206, 'own cores and own memory', {size:14, c:'soft'}); t(180, 236, 'nobody can slow down the others', {size:14, c:'neg'});
```
Three small GPUs from one H100. If C crashes, A and B do not notice.
:::

## First ask if you need it at all

You have four teams, and all of them want to use the **same** model of 8 GB. If each team starts its own copy, the weights are in memory four times. That is 32 GB, and each copy fills its own small batch.

One server for everybody holds the weights once. The questions of all teams go into [one batch](@batching). The memory that you saved is free for [caches](@cache-size). If the teams have fine-tuned versions, one server can hold one base model and [many small adapters](@serve-adapters).

So share the **server** when the model is the same. Share the **GPU** when the programs are different: a speech model beside a language model, notebooks of ten students, or two customers that must not touch each other.

## Three ways to share

| | Time slicing | MPS | MIG |
|---|---|---|---|
| How | Take turns | Run at the same moment | Cut the chip into real pieces |
| How many | You choose | Up to 48 | Up to 7 |
| Memory protected from the others | No | Yes | Yes |
| Own part of the memory speed | No | No | Yes |
| A crash can stop the others | Yes | Yes | No |
| Good for | Trying things out, old cards | Many small jobs of one team | Separate customers, steady speed |

The last row is our reading of the documentation, and the other rows are from NVIDIA's guides, read on 31 December 2026. MPS means Multi-Process Service. MIG means Multi-Instance GPU.

Taking turns has a price that people forget. It does not finish the work earlier. It makes everybody wait for everybody.

```python run type
def one_by_one(jobs):
    done, now = [], 0
    for j in jobs:
        now += j
        done.append(now)
    return done

def take_turns(jobs, slice_ms=5):
    left, done, now = list(jobs), [0] * len(jobs), 0
    while any(left):
        for i, ms in enumerate(left):
            if ms:
                used = min(slice_ms, ms)
                now, left[i] = now + used, ms - used
                if left[i] == 0:
                    done[i] = now
    return done

jobs = [100, 100, 100, 10]
for name, way in [("one by one", one_by_one), ("take turns", take_turns)]:
    done = way(jobs)
    print(f"{name}: ready at {done} ms, average {sum(done) / len(done):.0f}")
```

The short job wins a lot. The three equal ones all finish late. Time slicing is good for people who type in a notebook, and bad for equal, heavy jobs.

## The pieces of MIG

A piece has a name such as `3g.40gb`: 3 of 7 parts of the cores, with 40 GB of memory. You cannot cut wherever you like. These are the usual sizes, with the number that fit on one chip. (There is also a piece with 4 parts, and one with all 7.)

| Piece | H100 80 GB | H200 141 GB | B200 180 GB | B300 |
|---|---|---|---|---|
| Smallest (7) | 1g.10gb | 1g.18gb | 1g.23gb | 1g.34gb |
| Small, double memory (4) | 1g.20gb | 1g.35gb | 1g.45gb | 1g.67gb |
| 2 parts (3) | 2g.20gb | 2g.35gb | 2g.45gb | 2g.67gb |
| 3 parts (2) | 3g.40gb | 3g.71gb | 3g.90gb | 3g.135gb |

The RTX PRO 6000 can be cut into 4 pieces of 24 GB. **L4, L40S, A10 and all GeForce cards cannot be cut.** They are not in [NVIDIA's list](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/latest/supported-gpus.html). For them, only the first two ways are possible.

```sh plain gpu
$ sudo nvidia-smi -i 0 -mig 1
$ nvidia-smi mig -lgip
$ sudo nvidia-smi mig -cgi 3g.40gb,2g.20gb,2g.20gb -C
$ nvidia-smi -L
```

These commands switch MIG on, list the possible pieces, cut an H100, and show the names of the pieces. You give one of these names to a program in `CUDA_VISIBLE_DEVICES`. The pieces are gone after a restart, so put the commands in a start-up script.

You can also **rent** a piece. AWS has a part of an L4, from an eighth to a half (G6f, also in Mumbai). In India, Yotta lists a 10 GB piece of an H100 for ₹30,000 a month ([price page](https://shakticloud.ai/pricing), copy of 30 December 2026). If a month has 730 hours, that is about ₹41 an hour.

::: idea The rule for sharing
Same model: one server, one batch. Different programs that trust each other: MPS. Strangers, or a promise about speed: MIG.
:::

::: trap Time slicing "gives" each program a full memory
If you announce one GPU as four in Kubernetes, each program believes it has the whole memory. Nothing stops the first one from taking all of it, and the others then crash. NVIDIA's guide says that these copies have no memory or fault isolation. Give each server its own limit, for example `--kv-cache-memory-bytes` in vLLM. A newer way, a memory limit for each program enforced by CUDA 13.4, was [announced on 27 October 2026](https://developer.nvidia.com/blog/memory-enforced-gpu-sharing-in-kubernetes-with-nvidia-cuda-13-4/).
:::

::: exercise Find the smallest piece
Three models need 9 GB, 17 GB and 38 GB, with cache and working room. Which pieces of an H100 do they get, and do all three fit on one chip? (An H100 has 7 parts and 80 GB.)
---
```python run
pieces = [("1g.10gb", 1, 10), ("1g.20gb", 1, 20),
          ("2g.20gb", 2, 20), ("3g.40gb", 3, 40)]
parts = memory = 0
for need in (9, 17, 38):
    name, p, gb = next(x for x in pieces if x[2] >= need)
    parts, memory = parts + p, memory + gb
    print(f"{need:2} GB -> {name}")
print(f"together {parts} of 7 parts and {memory} of 80 GB")
```
By this sum they fit, with 10 GB left. The first two get only one part of the cores each, so they answer slowly. The chip also allows only certain layouts, so check with `-lgip`.
:::

::: quiz Two customers rent space on your one H100. You promised both a steady speed. What do you use?
- [ ] Time slicing, because each one gets the whole chip
- [ ] MPS, because it fills the gaps
- [x] MIG, because each one has its own cores and its own part of the memory speed
---
With the first two, a heavy job of one customer slows the other one down. A piece made by MIG has its own path to memory.
:::

::: recap
- The same model for many people belongs in one server with one batch.
- Time slicing takes turns, MPS mixes, MIG cuts.
- Only MIG protects speed as well as memory, and only some GPUs have it.
- You can rent a piece of a GPU too.
:::
