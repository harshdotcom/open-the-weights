---
title: Thousands of slow workers win
lead: "A model is mostly multiplying and adding, and the sums do not wait for each other. You measure how fast one processor core does them, then see why a GPU is built the other way round."
docs: CUDA programming model | https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html; RTX Blackwell architecture (PDF) | https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf
---
::: strip
```fig h=250 alt="A processor drawn as a square with four large cores and a lot of room for control and cache."
box(75, 40, 210, 166, '', {fill:'card'});
for (let i = 0; i < 4; i++) box(86 + (i % 2) * 98, 51 + Math.floor(i / 2) * 48, 90, 41, 'core', {fill:'pos', size:15});
box(86, 150, 188, 45, 'cache and control', {fill:'neg', size:15});
t(180, 26, 'CPU', {b:true, size:17}); t(180, 232, 'a few workers, each quick and clever', {size:14, c:'soft'});
```
A processor (CPU) has a few strong cores. Each can do a different job, jump around in a program, and finish one small task very soon.

```fig h=250 alt="A GPU drawn as a square of the same size filled with hundreds of tiny cores and memory at the sides."
chip(75, 40, 210, 166, {nx:16, ny:13, hbm:4});
t(180, 26, 'GPU', {b:true, size:17}); t(180, 232, 'very many workers, all doing the same step', {size:14, c:'soft'});
```
A graphics processor (GPU) fills the same space with small calculating units. One alone is slow. Together they do the same step on thousands of numbers.
:::

## What a model asks for

Nearly all the work of a language model is [a table of weights times a list of numbers](@matrices). Each weight is used once for each token: multiply, then add to a sum. That makes about **two operations for each weight and token**.

An 8B model that reads a prompt of 1,000 tokens therefore needs about 2 × 8 billion × 1,000 = 16 trillion operations. How long is that on your own computer? Measure one core.

```python run type vary
import time, torch
torch.set_num_threads(1)

n = 1024
a, b = torch.rand(n, n), torch.rand(n, n)
best = 9.0
for _ in range(6):
    start = time.perf_counter()
    a @ b
    best = min(best, time.perf_counter() - start)
ops = 2 * n ** 3
print(f"{ops / 1e9:.2f} billion operations in {best * 1000:.0f} ms")
speed = ops / best
print(f"one core: {speed / 1e9:.0f} billion a second")
print(f"16 trillion would take {16e12 / speed:.0f} seconds")
print(f"at 419 trillion a second: {16e12 / 419e12:.2f} seconds")
```

419 trillion a second is what NVIDIA states for the 16-bit matrix units of an RTX 5090. It is a peak on paper, and our core was measured, on 32-bit numbers, so this is not a fair race. A processor also has more than one core. But the distance is so large that none of this changes the answer.

## Why the work can be cut up

Speed from many workers only comes if they do not have to wait for each other. In a matrix product, every number of the result is its own small sum. No sum needs the result of another.

```fig w=360 h=210 alt="A result table of 6 by 10 cells. Each cell belongs to one of three groups of workers."
const names = ['worker 1', 'worker 2', 'worker 3'], cs = ['pos', 'hot', 'pos'];
for (let r = 0; r < 6; r++) for (let c = 0; c < 10; c++) path(`M${112 + c * 23} ${34 + r * 21 + Math.floor(r / 2) * 10}h20v18h-20z`, {fill: cs[Math.floor(r / 2)]});
names.forEach((s, i) => t(100, 58 + i * 52, s, {a:'end', size:14}));
t(227, 24, 'the result', {size:14, c:'soft'}); t(227, 198, '60 cells, 60 separate sums', {size:14, c:'soft'});
```

Check it with real weights: give Minnow's first layer eight tokens, cut the job in pieces, do the pieces in the wrong order, and put them together.

```python run hl=8-9
import torch
from minnow import load, tokenizer

m = load()
ids = tokenizer().encode("One morning, Asha went to the river").ids[:8]
x = m.model.embed_tokens.weight[ids]              # 8 tokens, 64 numbers each
W = m.model.layers[0].mlp.up_proj.weight.T        # 64 by 176 weights
pieces = {i: x[i:i + 2] @ W for i in (6, 0, 4, 2)}
joined = torch.cat([pieces[i] for i in sorted(pieces)])

print("sums in this one step:", joined.numel())
print("largest difference:", f"{(joined - x @ W).abs().max().item():.6f}")
```

1,408 sums, and they could all have run at the same moment. In an 8B model one such step has thousands of sums for every token.

::: hand Which of these can a GPU speed up?
Decide for each: can thousands of workers do it at the same time?

1. Make 10 million pixels of a photo lighter.
2. Follow a chain: open a letter, it names the next house, go there, open the next letter.
3. Write an answer of 200 tokens.
---
1. Yes. No pixel needs another one. This is what graphics cards were first made for.
2. No. Step 5 cannot start before step 4 is done. One quick worker is best.
3. Partly. The tokens come one after another, since each is [chosen from the text before it](@next-token). But inside each layer there are thousands of sums that can run together. The GPU makes each token quick, yet the 200 tokens still come one by one.
:::

::: idea Same step, many numbers
A GPU helps when you can say one instruction and mean thousands of numbers. If your job is one long chain of "then", buy a better CPU.
:::

::: trap "My processor is weak, so I need a GPU for everything"
The processor still loads files, cuts text into tokens, answers the network and starts each job on the GPU. If it is late, the GPU stands still and you pay for it. You will learn to see this in [Find the slow part](@find-bottleneck).
:::

::: exercise How large must the job be?
Sending work to a GPU costs a little time before it starts. Say the start costs 20 microseconds and the GPU then does 100 trillion operations a second, while your core does 100 billion a second and starts at once. From how many operations on is the GPU faster?
---
```python run
start, gpu, core = 20e-6, 100e12, 100e9
n = start / (1 / core - 1 / gpu)
print(f"about {n / 1e6:.1f} million operations")
for side in (64, 256):
    ops = 2 * side ** 3
    print(side, f"core {ops / core * 1e6:.1f} us, GPU {(start + ops / gpu) * 1e6:.1f} us")
```
With these round numbers, a product of two 64 by 64 tables is quicker at home. Minnow is that small, which is why the whole course runs without a GPU.
:::

::: quiz Why does a GPU not make one long answer 1,000 times faster when it can do 1,000 times more operations?
- [ ] Because GPUs are bad at multiplying
- [x] Because the tokens still come one after another, and each step also waits for the weights to arrive from memory
- [ ] Because the answer has to be shown on the screen
---
The sums inside one step run together, the steps do not. And each step must read all the weights it uses, which the [next lesson](@inside-gpu) follows into the chip.
:::

::: recap
- A model needs about two operations for each weight and token.
- In a matrix product no sum waits for another, so thousands of small workers can share it.
- A CPU is made for one long chain of different steps, a GPU for one step on very many numbers.
- Small jobs stay faster on the CPU, since starting the GPU has a price too.
:::
