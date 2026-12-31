---
title: The other large GPU maker
lead: "AMD's server GPUs give you more memory for each chip. Compare them fairly with NVIDIA's, and check the one thing that decides if they work for you: the software."
docs: AMD Instinct MI355X | https://www.amd.com/en/products/accelerators/instinct/mi350/mi355x.html; ROCm release notes | https://rocm.docs.amd.com/en/latest/about/release-notes.html; PyTorch on HIP | https://docs.pytorch.org/docs/2.16/notes/hip.html; vLLM GPU installation | https://docs.vllm.ai/en/stable/getting_started/installation/gpu/
---
::: strip
```fig h=310 alt="Four pairs of bars, AMD against NVIDIA, memory per GPU: 192 against 80, 256 against 141, 288 against 270, 432 against 288 GB."
t(180, 22, 'memory of one GPU, in GB', {size:14, c:'soft'});
[['MI300X', 192, 'H100', 80], ['MI325X', 256, 'H200', 141], ['MI355X', 288, 'B300', 270], ['MI455X', 432, 'Rubin', 288]].forEach(([a, m, n, k], i) => { const y = 38 + i * 66; bars(6, y, [[a, m, 'neg']], {w:200 * m / 432, lw:80, rh:27, max:m}); bars(6, y + 25, [[n, k, 'soft']], {w:200 * k / 432, lw:80, rh:27, max:k}); });
```
Cold bars are AMD, grey bars the NVIDIA GPU of about the same time. AMD leads in every pair.

```fig h=310 alt="A tower of layers: the chip, the driver and ROCm, PyTorch or vLLM, your model. The ROCm layer is marked."
[['your model', 'card'], ['PyTorch, vLLM, llama.cpp', 'card'], ['ROCm', 'hot'], ['the GPU', 'neg']].forEach(([l, f], i) => box(60, 28 + i * 60, 240, 48, l, {fill:f, b: f === 'hot'}));
t(180, 288, 'every layer must know the one below', {size:14, c:'soft'});
```
**ROCm** is AMD's answer to NVIDIA's CUDA: the software between your program and the chip. If one layer doesn't know the next, nothing runs.
:::

## The server GPUs

All figures on AMD's pages are **dense**, so you can compare them with NVIDIA's after you have [halved the sparse ones](@read-spec). Read on 31 December 2026.

| GPU | Memory | Speed of memory | FP8 | FP4 | Power | Suits |
|---|---|---|---|---|---|---|
| [MI300X](https://www.amd.com/en/products/accelerators/instinct/mi300/mi300x.html) (2023) | 192 GB | 5,300 GB/s | 2,610 TF | none | 750 W | a 70B model in 16 bits on one GPU |
| [MI325X](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/product-briefs/instinct-mi325x-datasheet.pdf) | 256 GB | 6,000 GB/s | 2,610 TF | none | 1,000 W | the same, with more people |
| [MI350P](https://www.amd.com/en/products/accelerators/instinct/mi350/mi350p.html) | 144 GB | 4,000 GB/s | 2,300 TF | 4,600 TF | 600 W | a card for a normal server: 70B to 120B in 8 bits |
| [MI355X](https://www.amd.com/en/products/accelerators/instinct/mi350/mi355x.html) (2025) | 288 GB | 8,000 GB/s | 5,000 TF | 10,100 TF | 1,400 W | hundreds of billions of weights on few GPUs |
| [MI455X](https://www.amd.com/en/products/accelerators/instinct/mi400/mi455x.html) (2026) | 432 GB | 23,300 GB/s | 20,100 TF | 40,300 TF | not stated | racks of 72 for the largest models |

There is also an MI350X, which is like the MI355X with less power (1,000 W): the same memory, about nine tenths of the compute. The MI455X comes in liquid-cooled racks called Helios. AMD said in [November 2026](https://newsroom.amd.com/documents/2026/11/84f4476b-f064-4f0f-957c-fe484853e178.pdf) that it had begun to ship in volume.

## What more memory buys you

Fewer GPUs for the same model. Take DeepSeek-V4.1-Flash, about [510 GB on disk](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214), and keep 15% of each GPU free for caches and working room.

```python run type hl=7
import math
size = 510                                   # GB of weights
gpus = {"H100": 80, "H200": 141, "B200": 180, "B300": 270,
        "MI300X": 192, "MI355X": 288, "MI455X": 432}

for name, memory in gpus.items():
    need = math.ceil(size / (memory * 0.85))
    print(f"{name:7} {need} GPUs, {need * memory - size:4} GB left")
```

Eight H100, or four MI300X. Fewer GPUs also means less [talking between them](@links). Programs often want 1, 2, 4 or 8 GPUs to cut the layers evenly, so a three in this list becomes a four in practice.

## Does your software run?

The layers of ROCm at the end of 2026:

- **ROCm 10.2** (18 November 2026) runs on Linux and Windows. Its notes list PyTorch 2.15 and vLLM 0.32, the server GPUs from MI100 to MI350, and at home the Radeon RX 7000 and 9000 cards and Ryzen AI Max. The MI400 family was not in the list we read.
- **vLLM** supports the MI200, MI300 and MI350 families, Radeon RX 7900 and 9000, and Ryzen AI. The MI350 family needs ROCm 7.0 or newer.
- **llama.cpp** can use AMD GPUs through HIP, the programming layer of ROCm, or through Vulkan.

PyTorch code usually stays the same. AMD's version keeps the word `cuda` on purpose, so `"cuda"` means "the GPU", whoever made it. This is how a program asks what it has:

```python run
import torch

if not torch.cuda.is_available():
    kind = "no GPU, use the processor"
elif torch.version.hip:
    kind = f"AMD, HIP {torch.version.hip}"
else:
    kind = f"NVIDIA, CUDA {torch.version.cuda}"
print(kind)
device = "cuda" if torch.cuda.is_available() else "cpu"
print(torch.ones(2, device=device) * 3)
```

This course ran on a computer without a GPU, so the first branch answered. On an MI300X with the ROCm build of PyTorch, the second one should.

::: trap pip install gave me the wrong vLLM
The ready-made vLLM for ROCm exists for **Python 3.14 only**. On another Python version, the installer quietly takes the CUDA build, and that fails on an AMD GPU. Use Python 3.14, and run the check above first.
:::

## At home

An RX 9070 XT has 16 GB, the [Radeon AI PRO R9700](https://www.amd.com/en/products/graphics/workstations/radeon-ai-pro/ai-9000-series/amd-radeon-ai-pro-r9700.html) 32 GB at 640 GB/s and 300 W, and a Ryzen AI Max+ shares up to 128 GB. They stand beside the others in [the lesson about desks](@desk-gpus). For chatting with a model they are fine. For learning to fine-tune, most guides and small libraries are written and tested on NVIDIA cards first, so expect more searching.

::: idea Test before you commit
Rent one hour of the exact AMD GPU, run your exact model with your exact serving program, and compare the tokens a second and the price. If it works in that hour, the badge on the chip doesn't matter.
:::

::: exercise Which one is cheaper for each token?
Crusoe lists the MI300X at $3.45 an hour and the H200 at $5.40 ([price page](https://www.crusoe.ai/cloud/pricing), matched by us from two lists in the same order). A dense 70B model in 8 bits is limited by memory speed. Compare the paper speed for each dollar.
---
```python run
for name, speed, dollars in [("MI300X", 5300, 3.45), ("H200", 4800, 5.40)]:
    limit = speed / 70
    print(f"{name:7} at most {limit:.0f} tokens a second,"
          f" {limit / dollars:.0f} for each dollar an hour")
```
On paper the MI300X is clearly ahead. The paper doesn't know how well your program is tuned for it, so this is a reason to test, not yet a reason to buy.
:::

::: quiz Your PyTorch script says device = "cuda". You start it on an MI300X with the ROCm build of PyTorch. What happens?
- [ ] It stops, because cuda belongs to NVIDIA
- [x] It runs on the AMD GPU
- [ ] It runs on the processor without a word
---
The ROCm build uses the same names, so most scripts need no change. Trouble comes from extra packages with their own CUDA code, which must exist in an AMD version too.
:::

::: recap
- AMD's server GPUs hold more than NVIDIA's of the same time, so a model needs fewer of them.
- AMD's figures are dense. Halve NVIDIA's sparse ones before you compare.
- ROCm takes the place of CUDA, and PyTorch keeps the word `cuda`.
- Check the versions of every layer, then test for an hour.
:::
