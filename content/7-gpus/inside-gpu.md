---
title: A walk across the chip
lead: "Follow one multiplication from the memory to the sum and back. You will see why a GPU that writes one answer for one person is almost asleep."
docs: NVIDIA Hopper Architecture In-Depth | https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/; CUDA programming model | https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html
---
::: strip
```fig h=300 alt="A map of an H100: 132 small squares in the middle, a cache strip, and five blocks of memory beside the chip."
t(180, 24, 'one H100', {b:true, size:17});
path('M96 40h168v196h-168z', {fill:'card'});
for (let i = 0; i < 132; i++) { const c = i % 12, r = Math.floor(i / 12), y = 46 + r * 14 + (r > 5 ? 26 : 0); path(`M${102 + c * 13.2} ${y}h11v11.5h-11z`, {fill: i === 17 ? 'hot' : 'pos'}); }
path('M102 131h156v20h-156z', {fill:'neg'}); t(180, 146, 'shared cache, 50 MB', {size:13, c:'on', free:true});
for (const [x, y] of [[34, 44], [34, 110], [34, 176], [272, 44], [272, 110]]) { path(`M${x} ${y}h54v58h-54z`, {fill:'neg'}); t(x + 27, y + 34, '16 GB', {size:14, c:'on', free:true}); }
t(180, 262, '132 working units (warm)', {size:14, c:'pos'}); t(180, 284, '80 GB of memory beside them (cold)', {size:14, c:'neg'});
```
The warm squares calculate. The cold blocks are the memory (HBM), stacked chips that sit right beside the processor. All weights live there.

```fig h=300 alt="One working unit in detail: registers, 128 small cores, 4 tensor cores and a local cache."
t(180, 24, 'one of the 132 units', {b:true, size:17, c:'hot'});
box(40, 40, 280, 202, '', {fill:'card'});
box(52, 51, 256, 34, 'registers, 256 KB', {fill:'neg'});
for (let i = 0; i < 128; i++) path(`M${54 + (i % 16) * 8} ${95 + Math.floor(i / 16) * 11}h6v8.5h-6z`, {fill:'pos'});
for (let i = 0; i < 4; i++) box(194 + (i % 2) * 58, 94 + Math.floor(i / 2) * 45, 54, 41, 'tensor\ncore', {fill:'pos', size:13});
box(52, 194, 256, 36, 'own cache, 256 KB', {fill:'neg'});
t(180, 264, 'left: 128 cores for single numbers', {size:14, c:'soft'}); t(180, 285, 'right: 4 cores for whole small tables', {size:14, c:'soft'});
```
Zoom on the yellow square. NVIDIA calls it a **streaming multiprocessor** (SM). The four **tensor cores** multiply small tables in one go, and do nearly all the work of a model.
:::

## The parts and their jobs

The numbers are from NVIDIA's [description of the H100](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/). Other GPUs have other counts, but the same parts.

| Part | How much in an H100 | Job |
|---|---|---|
| SM | 132 | runs threads, has its own small memory |
| Tensor core | 4 per SM, 528 in all | multiplies small tables of numbers |
| CUDA core | 128 per SM, 16,896 in all | one simple operation on one number |
| Registers and own cache | 256 KB each per SM | numbers in use right now |
| Shared cache (L2) | 50 MB | numbers used again soon |
| Memory (HBM) | 80 GB | all weights and all [KV caches](@kv-cache) |

How much larger is the memory than the shared cache? 80 GB divided by 50 MB is 1,600.

```fig h=182 alt="1600 small cells stand for the memory. One of them, yellow, is as large as the shared cache."
for (let i = 0; i < 1600; i++) path(`M${40 + (i % 80) * 3.5} ${22 + Math.floor(i / 80) * 6}h2.7v5h-2.7z`, {fill: i === 742 ? 'hot' : 'neg', op: i === 742 ? 1 : .55});
ring(40 + 22 * 3.5 + 1.4, 22 + 9 * 6 + 2.5, 9, {c:'hot', sw:2}); t(180, 166, 'all cells: the memory. One cell: the cache', {size:14, c:'soft'});
```

A model never fits in the cache. So for every token the chip must fetch the weights again from the memory outside. Keep this picture: it explains most of [part 6](@two-phases).

## What happens when you call a layer

A program that runs on the GPU is a **kernel**, for example "multiply these two tables". The processor puts it in a queue, and the GPU does the rest.

::: steps One kernel, four moments
```fig h=220 alt="The table is cut into blocks, each block goes to one SM."
t(180, 24, 'cut the job', {b:true}); for (let r = 0; r < 4; r++) for (let c = 0; c < 4; c++) path(`M${34 + c * 29} ${52 + r * 29}h26v26h-26z`, {fill: r === 1 && c === 2 ? 'hot' : 'neg'});
t(91, 194, 'the result table', {size:14, c:'soft'}); for (let i = 0; i < 16; i++) path(`M${232 + (i % 4) * 24} ${60 + Math.floor(i / 4) * 24}h20v20h-20z`, {fill: i === 6 ? 'hot' : 'pos'}); arrow([154, 110], [224, 110]); t(278, 194, 'the SMs', {size:14, c:'soft'});
```
The job is cut into **blocks** of threads. Each block goes to one SM and stays there.

```fig h=220 alt="32 threads in a row receive the same instruction."
t(180, 24, 'one order for 32 threads', {b:true}); box(110, 40, 140, 36, 'multiply', {fill:'hot'}); for (let i = 0; i < 32; i++) { const x = 38 + (i % 16) * 18, y = 122 + Math.floor(i / 16) * 26; path(`M${x} ${y}h14v20h-14z`, {fill:'pos'}); } arrow([180, 80], [180, 114]); t(180, 200, 'a warp: 32 threads, 32 numbers', {size:14, c:'soft'});
```
Inside the SM, threads walk in groups of 32, called a **warp**. All 32 get the same instruction, each for its own number.

```fig h=220 alt="Four warps over time. While one waits for memory another one calculates."
t(180, 24, 'never stand still', {b:true}); time(16, 44, 328, [['warp 1', [[0,2,'pos'],[2,8,'neg','waits'],[8,10,'pos']]], ['warp 2', [[2,4,'pos'],[4,10,'neg','waits']]], ['warp 3', [[4,6,'pos'],[6,10,'neg','waits']]], ['warp 4', [[6,8,'pos'],[8,10,'neg']]]], {lw:62, end:10});
```
Numbers from the memory take long to come. An SM of an H100 holds up to 64 warps, so while one waits, it works on another.

```fig h=220 alt="Some of the threads take one branch while the others stand still, then they change."
t(180, 24, 'when threads disagree', {b:true}); const row = (y, on, l) => { for (let i = 0; i < 16; i++) path(`M${104 + i * 15} ${y}h12v26h-12z`, {fill: on(i) ? 'pos' : 'n', c: on(i) ? undefined : 'line'}); t(94, y + 18, l, {a:'end', size:14}); };
row(52, i => true, 'before'); row(92, i => i % 3 === 0, 'if'); row(132, i => i % 3 !== 0, 'else'); t(180, 196, 'empty = stands still for this step', {size:14, c:'soft'});
```
If threads of one warp choose different ways in an `if`, the two ways run one after the other. Matrix products have no such choice, so they suit the chip perfectly.
:::

## Fetching is slower than calculating

An H100 can read 3,350 GB a second from its memory and do 990 trillion 16-bit operations a second (half of the 1,979 that NVIDIA states [with sparsity](https://www.nvidia.com/en-us/data-center/h100/)). A 16-bit weight is 2 bytes, and one token needs 2 operations with it. So one token needs **one operation for each byte that is read**. The chip could do almost 300.

```python run hl=5-6
read, maths = 3350e9, 990e12          # H100: bytes and operations a second
weights = 16.4e9                      # an 8B model in 16-bit, in bytes

for together in (1, 8, 64, 296, 1000):
    fetch = weights / read * 1000
    sums = weights * together / maths * 1000
    busy = sums / max(fetch, sums)
    print(f"{together:5} tokens: fetch {fetch:.1f} ms, sums {sums:5.2f} ms,"
          f" at most {busy:6.1%} busy")
```

Reading the weights takes 4.9 milliseconds, whether one token uses them or three hundred do. With one token the calculating units have work for a third of one percent of that time. These are limits on paper: the sum leaves out the KV cache, and no real program reaches 100%.

```fig w=360 h=240 alt="A curve that rises with the number of tokens computed together and is flat at 100 percent from about 296 tokens."
plot(56, 34, 280, 146, [{p:[1,2,4,8,16,30,50,70,100,130,170,210,250,295.5,2000].map(n => [n, Math.min(100, n * .3384)]), c:'pos'}], {xlog:true, y0:0, y1:110, xt:[[1,'1'],[10,'10'],[100,'100'],[1000,'1,000']], yt:[[0,'0%'],[50,'50%'],[100,'100%']], xl:'tokens that share one reading of the weights'});
t(150, 74, 'memory is\nthe limit', {size:14, c:'neg'}); t(303, 136, 'maths is\nthe limit', {size:14, c:'pos'});
```

This is the reason behind both halves of inference. A long prompt has hundreds of tokens that share one reading, so [reading a prompt](@two-phases) is limited by the maths. Writing one token at a time is limited by the memory. [Batching](@batching) puts many people into one reading, and that is how a server moves to the right on this curve.

::: trap "16,896 cores"
A CUDA core is not like a core of your laptop. It cannot run a program of its own. The part that comes closest to a processor core is the SM, and an H100 has 132 of those. Compare GPUs by their memory and by operations a second, never by the number of cores.
:::

::: exercise Is your graphics card better balanced?
An RTX 5090 reads 1,792 GB a second and does 419 trillion 16-bit operations a second. An L4 reads 300 GB and does 121 trillion. How many tokens must share one reading before the maths becomes the limit?
---
```python run
for name, gb, tera in [("RTX 5090", 1792, 419), ("L4", 300, 121)]:
    print(f"{name:9} {tera * 1e12 / (gb * 1e9):.0f} tokens")
```
Both are far above one. For one person at a desk, every GPU of today waits for its memory. That is why the memory speed is the number to look at.
:::

::: quiz You chat alone with a model on a big GPU. What is the chip doing most of the time?
- [ ] Multiplying, with all tensor cores full
- [x] Waiting for weights to arrive from its own memory
- [ ] Waiting for the processor to send the weights again
---
The weights already lie in the GPU's memory, but they must cross from there into the chip for every token. With one token at a time the sums are done long before the next weights arrive.
:::

::: recap
- An H100 is 132 units (SMs), each with four tensor cores and a little memory of its own.
- The weights live in the memory beside the chip and are read again for every token.
- 32 threads always do the same instruction, so tables suit a GPU and branches do not.
- One token alone leaves the chip waiting. About 300 tokens that share one reading fill an H100.
:::
