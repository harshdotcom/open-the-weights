---
title: Find the slow part
lead: "A GPU waits for whatever is slowest around it. Take one part away, time the step again, and the slow part shows itself."
docs: PyTorch performance tuning guide | https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html; DCGM feature overview | https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/feature-overview.html
---
::: strip
```fig h=240 alt="One worker loads a batch, then the GPU computes, then waits again for the next batch."
t(180, 26, 'load, then compute, then load', {b:true});
time(20, 52, 320, [['loader', [[0,6,'neg','load'],[8,14,'neg','load'],[16,22,'neg','load']]], ['GPU', [[6,8,'pos'],[14,16,'pos'],[22,24,'pos']]]], {lw:62, rh:46, end:24});
t(180, 200, 'busy 2 of every 8 units of time', {size:14, c:'pos'}); t(180, 224, 'a faster GPU would hardly help', {size:14, c:'soft'});
```
The GPU is fast and the loader is slow. For most of the time the expensive machine stands still.

```fig h=240 alt="Three loaders work at the same time and stay ahead, so the GPU never waits after the first batch."
t(180, 26, 'load ahead, with three workers', {b:true});
time(20, 48, 320, [['1', [[0,6,'neg','load'],[6,12,'neg','load'],[12,18,'neg','load'],[18,24,'neg','load']]], ['2', [[2,8,'neg','load'],[8,14,'neg','load'],[14,20,'neg','load']]], ['3', [[4,10,'neg','load'],[10,16,'neg','load'],[16,22,'neg','load']]], ['GPU', [[6,24,'pos','compute']]]], {lw:62, rh:36, end:24});
t(180, 224, 'after the first batch it never waits', {size:14, c:'pos'});
```
Same loader, same GPU. Three workers prepare the next batches while the GPU computes.
:::

## Five places to look

One training step is a chain. Text is read and cut into tokens, copied to the GPU, and calculated. With many GPUs, the results are also exchanged. Each part can be the slow one, and each has a different cure. So you measure first.

| Slow part | What you see | Quick test | Cure |
|---|---|---|---|
| Loading data | GPU-Util jumps between high and 0 | Use the same batch again and again | More loader workers; tokenise once and store the result |
| Copying to the GPU | Short gaps before each step | Time the copy alone | `pin_memory=True`; send less; keep data on the GPU |
| Memory speed | DRAM active near 0.8, tensor active low | Double the batch: the step takes hardly longer | Bigger batches, fewer bits |
| Calculation | Tensor active high | Double a batch that is already on the GPU: the step takes twice as long | You are near the limit. Go to [faster kernels](@go-faster) |
| The network | Two GPUs are not much faster than one | Run on one GPU and compare | Faster [links](@links), send less often |

The most useful test is the first one. If the program becomes much faster with the **same batch** each time, the GPU was never your problem.

```python run vary
import time, torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from minnow import load

class Stories(Dataset):
    def __len__(self): return 160
    def __getitem__(self, i):
        time.sleep(0.004)                     # a slow disk
        return torch.randint(3, 512, (65,))

m = load()
def per_step(batches, n=10):
    start = time.time()
    for _, b in zip(range(n), batches):
        loss = F.cross_entropy(m(b[:, :-1]).flatten(0, 1), b[:, 1:].flatten())
        loss.backward()
    return 1000 * (time.time() - start) / n

same = torch.randint(3, 512, (16, 65))
print(f"same batch again {per_step(same for _ in range(10)):4.0f} ms a step")
print(f"0 workers        {per_step(DataLoader(Stories(), 16)):4.0f} ms a step")
two = DataLoader(Stories(), 16, num_workers=2)
print(f"2 workers        {per_step(two):4.0f} ms a step")
```

The pause of 4 milliseconds for each text stands for a slow disk. The first line is the best that any loader can reach. The distance between line one and line two is the waiting time that you pay for.

## Ask the profiler

When the calculation is the slow part, the next question is **which** calculation. PyTorch has a profiler that times each operation. It works the same on a processor and on a GPU.

```python run vary
import os
os.environ["KINETO_LOG_LEVEL"] = "9"          # no messages of its own
import torch
from torch.profiler import profile, ProfilerActivity
from minnow import load

m, ids = load(), torch.randint(3, 512, (16, 100))
with torch.no_grad(), profile(activities=[ProfilerActivity.CPU]) as p:
    for _ in range(5):
        m(ids)
ops = [e for e in p.key_averages() if e.self_cpu_time_total > 0]
total = sum(e.self_cpu_time_total for e in ops)
ops.sort(key=lambda e: -e.self_cpu_time_total)
for e in ops[:5]:
    print(f"{e.key:20} {e.self_cpu_time_total / total:4.0%}  {e.count} calls")
```

`aten::` is the prefix of PyTorch's own operations. `mm` and `bmm` are [matrix products](@matrices). In a model as small as Minnow they take only a part of the time. The rest goes to `_softmax`, to masking, and to many small sums. A large model spends a much larger part in matrix products, because they grow fastest with the size.

On a GPU, add `ProfilerActivity.CUDA` to the list. If copying or masking is at the top there, you have found time to win.

::: idea One change, one measurement
Write down tokens a second. Change one thing. Measure again. Keep the change only if the number went up.
:::

::: trap Timing a GPU without waiting for it
A GPU works on its own. Python gives it a job and goes on at once, so a stopwatch around `model(x)` measures only the handing over. Call `torch.cuda.synchronize()` before you start and before you stop the clock. The opposite mistake costs speed: each `print(loss)` or `.item()` forces Python to wait for the GPU. Do that every 50 steps, not on every step.
:::

::: hand What does a better loader give?
One step needs 30 ms to load and 10 ms to compute, one after the other. You can buy a GPU that computes twice as fast, or load ahead with enough workers. Which one helps more?
---
Now: 30 + 10 = 40 ms. A GPU that is twice as fast: 30 + 5 = 35 ms, so the program runs 1.14 times as fast, for a much higher price. Loading ahead: the step takes only the 10 ms of the calculation, so it runs 4 times as fast, with the GPU you have.
:::

::: exercise How many workers are enough?
Loading one batch takes 30 ms in one worker, and the GPU needs 8 ms for a step. How many workers keep the GPU busy? Write the rule in code and try it for a few other pairs.
---
```python run
from math import ceil

for load_ms, step_ms in [(30, 8), (30, 40), (120, 15)]:
    n = ceil(load_ms / step_ms)
    print(f"load {load_ms:3} ms, step {step_ms:2} ms -> {n} workers")
```
In the time of one GPU step, the workers together must finish at least one batch. Real loading times vary, so take one or two more. More workers than processor cores do not help when the work is calculation, such as cutting text into tokens.
:::

::: quiz You train on one batch that stays on the GPU, so nothing is loaded. You double its size, and a step takes almost exactly twice as long. What is the limit?
- [ ] The loader, because it must read twice as much
- [x] Calculation, because the cores were already full
- [ ] Nothing, the GPU still has free cores
---
If cores were free, a larger batch would fill them and the step would grow less than double. Do this test with a batch that is already on the GPU. A slow loader also needs twice as long for twice the data, and the two would look the same.
:::

::: recap
- A step is a chain: load, copy, compute, exchange. The slowest part sets the speed.
- Repeat one batch: if that is much faster, the loader is slow.
- Double the batch: if the step grows little, the GPU was not full.
- Wait for the GPU before you read the clock.
:::
