---
title: What 100% busy really means
lead: "The percentage that everybody looks at says only that something was running. Four other numbers tell you whether the GPU is really used."
docs: nvidia-smi manual | https://docs.nvidia.com/deploy/nvidia-smi/index.html; DCGM feature overview | https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/feature-overview.html
---
::: strip
```fig h=270 alt="A chip of 100 cores with only two at work. The meter says 100 percent."
t(180, 26, 'GPU-Util: 100%', {size:19, b:true, c:'hot'});
for (let r = 0; r < 10; r++) for (let c = 0; c < 10; c++) heat(r === 4 && (c === 4 || c === 5) ? 1 : .03, 1, 90 + c * 18, 44 + r * 18, 18, 18, 3, 2);
t(180, 250, '2 of 100 cores work, all the time', {size:14, c:'soft'});
```
One small program runs without a break on two cores. The meter shows its highest value.

```fig h=270 alt="The same chip with 92 of 100 cores at work. The meter also says 100 percent."
t(180, 26, 'GPU-Util: 100%', {size:19, b:true, c:'hot'});
for (let r = 0; r < 10; r++) for (let c = 0; c < 10; c++) heat((r * 10 + c * 7) % 100 % 13 === 6 ? .03 : 1, 1, 90 + c * 18, 44 + r * 18, 18, 18, 3, 2);
t(180, 250, '92 of 100 cores work, all the time', {size:14, c:'soft'});
```
Almost every core works. The meter shows the same value. From this number alone you cannot tell the two apart.
:::

## The meter answers a small question

You rent a GPU, start your program, and type `nvidia-smi`. In the column **GPU-Util** you read 100%. It is natural to think that the GPU can do no more.

NVIDIA's manual says what the number is: the part of the last moment "during which one or more kernels was executing on the GPU". A [kernel](@inside-gpu) is one piece of work sent to the GPU. So the meter answers "was anything running?". It does not answer "how much of the chip was running?".

You can rebuild the meter in a few lines. Each job below has a start, an end, and the share of the cores that it uses.

```python run type
def meters(jobs, window=100):
    any_work = [0] * window
    cores = [0.0] * window
    for start, end, share in jobs:
        for ms in range(start, end):
            any_work[ms] = 1
            cores[ms] += share
    return sum(any_work), sum(cores)

programs = {
    "tiny job, no break": [(0, 100, 0.02)],
    "big job, long waits": [(0, 20, 0.95), (50, 70, 0.95)],
    "big job, no break": [(0, 100, 0.92)]}
for name, jobs in programs.items():
    util, active = meters(jobs)
    print(f"{name:20} GPU-Util {util:3}%   cores busy {active:3.0f}%")
```

The first program looks perfect on the usual meter and uses one fiftieth of the chip. The second looks bad on the usual meter, although its cores do much more work.

A **low** GPU-Util is still useful news: the GPU is waiting for something. Only a high one tells you little.

## Four numbers that tell more

NVIDIA has a second tool, **DCGM** (Data Center GPU Manager). It reads counters inside the chip. It needs administrator rights, so on some rented machines you may not have it. Each counter has a number, which is safer to use than its name, because the names have changed between versions.

| Counter | It answers | How to read it |
|---|---|---|
| 1002, SM active | How many cores have work? | NVIDIA: 0.8 or more is needed for good use, but does not prove it. Under 0.5 probably means poor use |
| 1003, SM occupancy | How full are those cores? | Higher is not always better |
| 1004, tensor active | Is the matrix maths running? | High when reading prompts and when training |
| 1005, DRAM active | Is memory moving data? | About 0.8 is the most you will see in practice |

An SM is one core of an NVIDIA GPU. A core that waits for memory still counts as active, which is why you read 1002 together with 1004 and 1005.

```sh plain gpu
$ nvidia-smi dmon
$ dcgmi dmon -e 1002,1003,1004,1005
```

The first command prints one line a second for each GPU. The second prints the four counters.

```fig w=720 h=250 alt="Two patterns of the counters. Writing tokens for one person: memory high, tensor low. Training: tensor high." cap="Two healthy patterns. The heights are drawn by hand to show the shape. They are not measurements."
t(170, 28, 'writing tokens', {b:true}); t(540, 28, 'training, or reading prompts', {b:true});
bars(20, 50, [['cores have work', 88, 'pos'], ['matrix maths', 14, 'pos'], ['memory moves', 78, 'neg']], {w:160, lw:125, rh:44, max:100, fmt: v => v > 50 ? 'high' : 'low'});
bars(390, 50, [['cores have work', 92, 'pos'], ['matrix maths', 70, 'pos'], ['memory moves', 45, 'neg']], {w:160, lw:125, rh:44, max:100, fmt: v => v > 60 ? 'high' : 'middle'});
t(170, 215, 'the limit is memory speed', {c:'neg', size:14}); t(540, 215, 'the limit is calculation', {c:'pos', size:14});
```

Low tensor activity while a model writes is therefore not a mistake in your set-up. Writing is [limited by memory speed](@speed-limit). The cure is to let many people share each reading of the weights, which is what [batching](@batching) does.

## The number that counts in the end

Meters can mislead. Useful work cannot. Measure tokens a second, and compare with what the data sheet would allow.

- **Writing**: tokens a second × bytes of weights read for each token, divided by the memory bandwidth.
- **Training**: a good estimate is 6 calculations for each weight and each token (see [What a training run costs](@training-bill)). Divide by the peak speed at your number format.

```python run
# writing, one person: 8B model in 8 bits on an L4 (300 GB/s)
weights_gb, speed_gb, seen = 8, 300, 24
limit = speed_gb / weights_gb
print(f"writing:  {seen} of {limit:.1f} tokens/s = {seen / limit:.0%} of the limit")

# training: 8B model on an H100 SXM (990 TFLOPS dense in BF16)
params, seen, peak = 8e9, 8000, 990e12
used = 6 * params * seen
print(f"training: {used / 1e12:.0f} of {peak / 1e12:.0f} TFLOPS"
      f" = {used / peak:.0%} of the peak")
```

The two speeds that were "seen" are examples: put in your own. The limits come from the makers' pages, read on 31 December 2026 (see the [GPU table](@gpu-table)). Nobody reaches 100% here. What helps is the comparison with yourself: write the number down, change one thing, and look again.

::: idea Trust work, not meters
A GPU is well used when it makes many useful tokens for each hour you pay. Read the meters to find out **why** it does not.
:::

::: trap "Memory-Util 40%, so 60% of the memory is free"
Memory-Util is also a share of **time**: how long memory was being read or written. How full the memory is stands in another place, as used and total, for example 61 of 80 GB. And a server such as vLLM takes nearly all free memory at the start for its [cache](@cache-size), so a full memory is normal there.
:::

::: exercise Read three dashboards
Write a small function that takes the core, tensor and memory counters (0 to 1) and names the most likely situation. Try it on three machines: `(0.12, 0.05, 0.04)`, `(0.90, 0.10, 0.78)` and `(0.94, 0.71, 0.40)`.
---
```python run
def read(sm, tensor, dram):
    if sm < 0.5:
        return "cores wait: look for a slow loader or tiny batches"
    if dram > 0.65 and tensor < 0.3:
        return "memory is the limit: normal when writing tokens"
    if tensor > 0.5:
        return "matrix maths runs: training or reading prompts"
    return "mixed: use a profiler"

for m in [(0.12, 0.05, 0.04), (0.90, 0.10, 0.78), (0.94, 0.71, 0.40)]:
    print(m, "->", read(*m))
```
The border values are a rule of thumb, apart from the 0.5, which is NVIDIA's. How to find the slow part is the next lesson, [Find the slow part](@find-bottleneck).
:::

::: quiz GPU-Util shows 100% all day. What do you know for certain?
- [ ] The GPU is too small for the job
- [ ] All cores are at work
- [x] There was always at least one piece of work running
---
The meter counts time, not cores. The GPU may be full, or almost empty.
:::

::: recap
- GPU-Util says whether anything was running, not how much of the chip.
- Low is a clear sign of waiting. High proves nothing.
- Read cores (1002), matrix maths (1004) and memory (1005) together.
- The last judge is tokens a second against the limit of the data sheet.
:::
