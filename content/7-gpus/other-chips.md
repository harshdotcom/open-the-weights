---
title: Chips that are not GPUs
lead: "Google, Amazon, Intel, Apple, Groq and Cerebras build their own chips for models. Learn which of them you can buy, which you can only rent, and what each is good at."
docs: Google TPU7x (Ironwood) | https://docs.cloud.google.com/tpu/docs/tpu7x; AWS Trainium | https://aws.amazon.com/ai/machine-learning/trainium/; Cerebras CS-4 | https://www.cerebras.ai/cs4; Intel Gaudi 3 white paper (PDF) | https://cdrdv2-public.intel.com/817486/gaudi-3-ai-accelerator-white-paper.pdf
---
::: strip
```fig h=320 alt="Three shelves. Rent only: Google TPU, AWS Trainium and Inferentia. Mostly as a service: Groq and Cerebras. Buy: Apple Macs, Intel Arc, Intel Gaudi."
[['rent from one cloud', [['Google TPU', 100], ['Trainium', 90], ['Inferentia', 90]]], ['send requests to it', [['Groq', 90], ['Cerebras', 100]]], ['buy it', [['Mac', 70], ['Intel Arc', 90], ['Intel Gaudi', 110]]]].forEach(([l, a], i) => { const y = 34 + i * 100; t(24, y - 8, l, {a:'start', b:true}); let x = 24; a.forEach(([n, w]) => { box(x, y + 6, w, 46, n, {fill: ['neg', 'pos', 'sand'][i], size:14}); x += w + 12; }); path(`M16 ${y + 55}h328v7h-328z`, {fill:'soft'}); });
t(180, 312, 'how you reach each chip', {size:13, c:'soft'});
```
Most of these chips never come to your desk. What counts is the way you reach them.

```fig h=320 alt="A map of memory size and memory speed. Most chips stand together between 100 and 500 GB and a few terabytes a second. Cerebras stands alone, thousands of times higher."
const g = plot(62, 38, 276, 214, [{p:[[20, 600], [700, 600]], c:'line', sw:1}], {xlog:true, ylog:true, x0:20, x1:700, y0:600, y1:60e6, xt:[[30,'30'],[100,'100'],[500,'500']], yt:[[1e3,'1 TB'],[1e4,'10 TB'],[1e5,'100 TB'],[1e6,'1 PB'],[1e7,'10 PB']], xl:'memory of one chip, GB', yl:'memory speed, a second'});
[['Cerebras WSE-3', 44, 21e6, 'pos', 12, 5, 'start'], ['H100', 80, 3350, 'soft', -10, 0, 'end'], ['TPU Ironwood', 206, 7380, 'neg', -2, -11, 'middle'], ['Trainium3', 144, 4900, 'neg', 0, 21, 'middle'], ['M5 Ultra', 512, 1200, 'neg', -4, -12, 'middle']].forEach(([n, x, y, c, dx, dy, a]) => { const q = g.at(x, y); dot(...q, 5.5, c); t(q[0] + dx, q[1] + dy, n, {a, size:13.5, c: c === 'soft' ? 'soft' : 'ink'}); });
```
Each line up is ten times faster. Cerebras puts the memory **on** the chip: very fast, but one chip holds less than an H100.
:::

## Rent only: the clouds' own chips

Google and Amazon make chips for their own data centres and rent them out. You can't buy one.

| Chip | Memory | Speed of memory | Compute | Suits |
|---|---|---|---|---|
| [TPU v5e](https://docs.cloud.google.com/tpu/docs/v5e) | 16 GiB | 819 GB/s | BF16 197 TF | small models, cheap |
| [TPU v6e, Trillium](https://docs.cloud.google.com/tpu/docs/v6e) | 32 GB | 1,638 GB/s | BF16 918 TF | training and serving middle models |
| [TPU7x, Ironwood](https://docs.cloud.google.com/tpu/docs/tpu7x) | 192 GiB | 7,380 GB/s | FP8 4,614 TF | the largest models, up to 9,216 chips together |
| [Inferentia2](https://aws.amazon.com/ai/machine-learning/inferentia/) (AWS) | 32 GB | not on the page | FP16 190 TF | serving small models |
| [Trainium2](https://aws.amazon.com/ai/machine-learning/trainium/) (AWS) | 96 GB | 2,900 GB/s | FP8 1,300 TF | training, and serving up to about 70B |
| [Trainium3](https://aws.amazon.com/ec2/instance-types/trn3/) (AWS) | 144 GB | 4,900 GB/s | FP8 2,520 TF | large models, up to 144 chips together |

Google does not say on these pages if its figures are dense. Two newer chips, TPU 8t for training and 8i for serving, were "coming soon" on a page of October 2026. All read on 31 December 2026.

**The software is the price of entry.** TPUs work best with Google's JAX. vLLM and SGLang run on them too. Trainium needs Amazon's Neuron software. A script from the internet that says `cuda` will not start on either, so expect to change code, and expect to stay with that cloud.

::: note From India
Amazon [lists](https://docs.aws.amazon.com/ec2/latest/instancetypes/ec2-instance-regions.html) Trainium2 in Mumbai and Hyderabad, and Inferentia2 in Mumbai. Google's TPU price page named no Indian region. If your data must stay in the country, start with the [providers in India](@providers-india).
:::

::: trap A cheap hour, an expensive week
A chip that costs a third less an hour is not cheaper if you need a week to make your code run on it. For a first project take a GPU. Look at these chips when one steady job runs all month and the bill is worth the work.
:::

## Send requests: memory on the chip

Every GPU fetches weights from the memory beside it, and [that trip sets the speed](@speed-limit) for one person. Two makers removed the trip. They put the weights into SRAM, the fast kind of memory that normally is only a small cache.

The cost is size. How many chips does a 70B model in 8 bits need, only to hold its weights?

```python run type
import math
weights = 70                                        # GB
one_chip = {"NVIDIA Groq 3 LPU": 0.5, "Cerebras WSE-3": 44,
            "TPU v6e": 32, "Trainium3": 144, "H200": 141}

for chip, memory in one_chip.items():
    print(f"{chip:18} {memory:5} GB   {math.ceil(weights / memory):4} chips")
```

(The sizes of the Groq and Cerebras chips come from reports by [Tom's Hardware](https://tomshardware.com/pc-components/gpus/nvidia-removes-rubin-cpx-accelerators-from-its-roadmap-groq-3-lpus-take-center-stage-as-cpx-is-removed) and [ServeTheHome](https://www.servethehome.com/cerebras-intros-faster-wse-3-turbo-processor-and-first-rack-scale-cs-4-system/), not from the makers' own pages.)

So these machines are racks for companies. You meet them as an API: you send text, and the answer comes very fast. Groq lists gpt-oss-120b at [500 tokens a second](https://console.groq.com/docs/models), a speed that it states itself. You choose from their list of models. You don't load a file of your own, as you do on a GPU.

::: case Did NVIDIA buy Groq?
No, though many people say so. On 24 December 2025 the two companies signed a licence that is [not exclusive](https://groq.com/newsroom/groq-and-nvidia-enter-non-exclusive-inference-technology-licensing-agreement-to-accelerate-ai-inference-at-global-scale). Groq's founder moved to NVIDIA, and Groq goes on as its own company with its own cloud. NVIDIA now sells a rack built on that licence, the [Groq 3 LPX](https://nvidianews.nvidia.com/news/nvidia-groq-3-lpx-now-in-full-production-with-world-class-speed-for-agentic-ai).
:::

## Buy: Apple and Intel

| Product | Memory | Speed of memory | Software | Suits |
|---|---|---|---|---|
| [Mac, M5 Max or Ultra](https://support.apple.com/en-us/128107) | 128 or 512 GB | 614 or 1,200 GB/s | MLX, llama.cpp | one person, large models at a desk |
| [Arc Pro B60](https://download.intel.com/newsroom/2025/client-computing/Intel-Arc-Pro-B60-Data-Sheet.pdf) | 24 GB | 456 GB/s | llama.cpp, vLLM (basic) | small models at a desk |
| [Gaudi 3](https://cdrdv2-public.intel.com/817486/gaudi-3-ai-accelerator-white-paper.pdf) | 128 GB | 3,700 GB/s | a vLLM add-on | servers of companies that already use it |

An Arc is a GPU, only from a third maker. A Mac is an everyday computer that happens to be good at holding large models. You met both in [GPUs for your own desk](@desk-gpus).

::: exercise More speed for each dollar
Google's price page (a copy of [27 October 2026](https://cloud.google.com/tpu/pricing), US regions) lists for one chip and hour: v5e $1.20, Trillium $2.70, Ironwood $12.00. Work out the memory speed and the BF16 compute for each dollar. Which chip would you look at first for serving one user at a time, and which for training? (Ironwood does 2,307 TF in BF16.)
---
```python run
chips = {"v5e": (1.20, 819, 197), "Trillium": (2.70, 1638, 918),
         "Ironwood": (12.00, 7380, 2307)}
for name, (dollars, speed, maths) in chips.items():
    print(f"{name:9} {speed / dollars:4.0f} GB/s and"
          f" {maths / dollars:4.0f} TF for each dollar an hour")
```
Memory speed costs nearly the same everywhere, so take the chip on which your model fits. For maths, Trillium gives most for a dollar. Ironwood is worth its price when a model needs a lot of memory on each chip.
:::

::: quiz A friend wants to run a fine-tuned model of their own, and change it every week. Which way fits worst?
- [ ] A rented GPU
- [x] An API that runs on Groq or Cerebras chips
- [ ] A Mac with enough memory
---
Such an API serves a list of models that its owner chose. On a GPU or a Mac you load any file you like, as often as you like.
:::

::: recap
- TPU, Trainium and Inferentia can only be rented, each from its own cloud.
- Groq and Cerebras keep weights on the chip: very fast answers, very many chips, used through an API.
- Macs and Intel cards are the ones you can put on a desk.
- Before the price, ask which software the chip needs.
:::
