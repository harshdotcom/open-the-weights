---
title: GPUs for your own desk
lead: "Gaming cards are fast and small, computers with shared memory are large and slow. See which model fits which machine at home, and how fast it can write at best."
docs: RTX Blackwell architecture (PDF) | https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf; DGX Spark hardware | https://docs.nvidia.com/dgx/dgx-spark/hardware.html; Mac Studio specifications | https://support.apple.com/en-us/128107
---
::: strip
```fig h=310 alt="Five machines as tanks. The height is the memory, the width of the tap below is the memory speed. The RTX 5090 is a tiny tank with a wide tap, the DGX Spark a tall tank with a thin tap."
[['RTX 5090', 32, 1792], ['PRO 6000', 96, 1792], ['Spark', 128, 273], ['M5 Max', 128, 614], ['M5 Ultra', 512, 1200]].forEach(([n, m, b], i) => { const x = 8 + i * 70, H = 185 * m / 512, W = 50 * b / 1792; path(`M${x + 5} ${222 - H}h54v${H}h-54z`, {fill:'neg'}); path(`M${x + 32 - W / 2} 225h${W}v36h${-W}z`, {fill:'pos'}); t(x + 32, 222 - H - 8, `${m} GB`, {size:14, mono:true}); t(x + 32, 282, n, {size:13}); });
t(136, 24, 'tank = memory, tap = speed', {size:14, c:'soft'}); t(180, 303, 'both true to scale', {size:13, c:'soft'});
```
The RTX 5090 pours fast from a tiny tank. The DGX Spark has four times the tank and a thin tap. There is no cheap machine with both.

```fig h=310 alt="Tokens a second at best for a 70B model in 4 bits: Ryzen 7, Spark 8, M5 Max 18, M5 Ultra 34, RTX PRO 6000 51. The RTX 5090 cannot hold it."
t(180, 24, 'a dense 70B model in 4 bits', {b:true});
bars(6, 40, [['Ryzen AI Max+', 7.3, 'pos'], ['DGX Spark', 7.8, 'pos'], ['M5 Max', 17.5, 'pos'], ['M5 Ultra', 34.3, 'pos'], ['RTX PRO 6000', 51.2, 'pos']], {w:170, lw:112, rh:36, fmt:v => v.toFixed(0)});
t(108, 244, 'RTX 5090', {a:'end', size:14}); t(120, 244, 'too small', {a:'start', size:14, c:'hot'});
t(180, 284, 'tokens a second at best, one person', {size:14, c:'soft'});
```
Speed of the tap divided by 35 GB of weights. These are limits on paper. The real speed is lower.
:::

## Cards for a normal computer

You add a card to a desktop with a free slot and a strong enough power supply. Compute is dense. Prices are what the maker named **at the launch**, in the USA. They are not today's price in your shop.

| Card | Memory | Speed | FP16 | Power | At launch | Suits |
|---|---|---|---|---|---|---|
| [RTX 5060 Ti 16 GB](https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5060-family/) | 16 GB | not on the page | not on the page | 180 W | $429 | first steps, 8B models |
| [RX 9070 XT](https://www.amd.com/en/products/graphics/desktops/radeon/9000-series/amd-radeon-rx-9070xt.html) (AMD) | 16 GB | 640 GB/s | 195 TF | 304 W | $599 | the same |
| [RTX 5070 Ti](https://www.nvidia.com/en-us/geforce/news/rtx-50-series-graphics-cards-gpu-laptop-announcements/) | 16 GB | 896 GB/s | 176 TF | 300 W | $749 | 8B to 14B, faster |
| [RTX 3090](https://nvidianews.nvidia.com/news/nvidia-delivers-greatest-ever-generational-leap-in-performance-with-geforce-rtx-30-series-gpus) (2020) | 24 GB | 936 GB/s | 142 TF | 350 W | $1,499 | about 30B in 4 bits, second-hand |
| [RTX 4090](https://nvidianews.nvidia.com/news/nvidia-delivers-quantum-leap-in-performance-introduces-new-era-of-neural-rendering-with-geforce-rtx-40-series) (2022) | 24 GB | 1,008 GB/s | 330 TF | 450 W | $1,599 | the same, and fine-tuning small models |
| [RTX 5090](https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf) | 32 GB | 1,792 GB/s | 419 TF | 575 W | $1,999 | 30B in 4 bits with a long text |
| [Arc Pro B70](https://www.intel.com/content/dam/www/central-libraries/us/en/documents/2026-03/datasheet-b70-gpu.pdf) (Intel) | 32 GB | 608 GB/s | not listed | 160 to 290 W | from $949 | much memory for the money, fewer programs |
| [RTX PRO 6000](https://www.nvidia.com/content/dam/en-zz/Solutions/design-visualization/quadro-product-literature/pdf/NVIDIA-RTX-Blackwell-PRO-GPU-Architecture-v1_1.pdf) | 96 GB | 1,792 GB/s | 504 TF | 600 W, or 300 W (Max-Q) | none named | 70B in 4 or 8 bits at a desk |

The RTX 3090 has no FP8 and no FP4 units, and the 4090 no FP4. They can still hold such models, as [the data sheet lesson](@read-spec) explains.

## Computers with one shared memory

In these machines the processor and the GPU use the same memory. So a computer with 128 GB can give most of it to a model.

| Machine | Memory, at most | Speed | Power or price | Suits |
|---|---|---|---|---|
| [Ryzen AI Max+ 395](https://www.amd.com/en/products/processors/laptop/ryzen/ai-300-series/amd-ryzen-ai-max-plus-395.html) (AMD) | 128 GB | 256 GB/s | 45 to 120 W | large mixture-of-experts models, quietly |
| [DGX Spark](https://docs.nvidia.com/dgx/dgx-spark/hardware.html) (NVIDIA) | 128 GB | 273 GB/s | $4,699 since [February 2026](https://forums.developer.nvidia.com/t/2-23-2026-price-change-announcement/361713) | the same, with NVIDIA's software |
| [Mac mini, M6](https://support.apple.com/en-us/128108) | 32 GB | 170 GB/s | | 8B models |
| [Mac, M5 Max](https://support.apple.com/en-us/128107) | 128 GB | 614 GB/s | Mac Studio from $2,499 | 30B to 70B in 4 bits |
| [Mac Studio, M5 Ultra](https://support.apple.com/en-us/128107) | 512 GB | 1,200 GB/s | from $5,499 | hundreds of billions of weights in 4 bits |

Apple's prices are for the smallest version. More memory costs more. All read on 31 December 2026.

## Which model on which machine?

```python run type hl=8-10
machines = {"RTX 5070 Ti": (16, 896), "RTX 3090": (24, 936),
            "RTX 5090": (32, 1792), "DGX Spark": (128, 273),
            "Mac M5 Ultra": (512, 1200)}
models = {"8B": 4.5, "32B": 18, "70B": 39.4}         # GB at 4.5 bits

print(" " * 13 + "".join(f"{m:>8}" for m in models))
for name, (memory, speed) in machines.items():
    fits = [f"{speed / gb:.0f}" if gb * 1.15 + 1 < memory else "-"
            for gb in models.values()]
    print(f"{name:13}" + "".join(f"{f:>8}" for f in fits))
```

A dash means that the weights and a little room do not fit. Real 4-bit files use about 4.5 bits for each weight. As a rule of thumb, a person reads about 5 tokens a second, so even the slowest line is quick enough to read, if the real speed comes near this limit. For a program that writes code or thinks for 5,000 tokens first, 7 tokens a second means waiting for twelve minutes.

## Why experts love slow memory

A [mixture-of-experts model](@experts) must be in memory as a whole, but reads only a small part for each token. That is exactly what a machine with a big tank and a thin tap can do.

::: exercise A 117B model on a DGX Spark
gpt-oss-120b has 117 billion weights in 65.3 GB, and uses 5.1 billion for each token. Work out the average bits for a weight, the bytes for a token, and the speed limit at 273 GB/s. Compare with a dense 70B model in 39.4 GB.
---
```python run
bits = 65.3e9 * 8 / 117e9
per_token = 5.1e9 * bits / 8
print(f"{bits:.1f} bits a weight, {per_token / 1e9:.1f} GB for a token")
print(f"experts   at most {273e9 / per_token:.0f} tokens a second")
print(f"dense 70B at most {273 / 39.4:.0f} tokens a second")
```
The larger model can write more than ten times as fast. If you buy a shared-memory machine, look for models with names such as [35B-A3B](@model-map), where A3B means 3 billion active.
:::

::: trap Two cards are not one large card
Two 24 GB cards hold a 40 GB model, because the program puts some layers on each. But one person does not get double speed: for each token the cards [work one after the other](@links). Check also the slots, the heat, and the power supply: two 450 W cards need 900 W before the rest of the computer.
:::

::: note Buy or rent?
Rent the GPU that you think of buying for one evening first, and try your own model on it. How to do that safely is in [Rent your first GPU](@rent-first-gpu).
:::

::: quiz You want to run an 8B model as fast as possible, and nothing larger. What do you choose?
- [ ] DGX Spark, because it has 128 GB
- [x] RTX 5090, because the model fits and the memory is fastest
- [ ] Mac M5 Ultra, because it has the most memory
---
Once the model fits, extra memory adds no speed. The RTX 5090 reads 1,792 GB a second, the M5 Ultra 1,200, the Spark 273.
:::

::: recap
- A 16 GB card runs 8B models well, 24 to 32 GB runs about 30B in 4 bits, 96 GB runs 70B.
- Shared-memory machines hold far more, but read slowly. The M5 Ultra is the exception, at its price.
- Mixture-of-experts models suit big, slow memory.
- A launch price in dollars is not a price in your shop.
:::
