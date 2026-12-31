---
title: Every GPU, side by side
lead: "Memory, speed, power and use of each GPU and AI chip in this course. Press a column head to sort by it."
---
Read on 31 December 2026, from the makers' own pages unless a note says otherwise. The name in the first column opens the page that the row was read from.

- **Memory** decides what fits. **Bandwidth** decides how fast one answer is written. **FP16, FP8 and FP4** (compute at 16, 8 and 4 bits for each number) decide how fast prompts are read and models are trained. [How to read a data sheet](@read-spec) explains all of them.
- TF is teraflops: a million million sums a second. PF is petaflops, a thousand times more. Every figure is a peak that real work does not reach.
- All compute here is **dense**: normal maths. Many makers print a "sparse" number, which is twice as high because it assumes that half of the numbers are zero.
- **calc** marks a number that we worked out, mostly by halving a sparse figure or by dividing or multiplying for a whole server.
- **-** means that the page gave no figure. **none** means that the chip has no such mode, or that the maker lists none.
- Power is the highest setting listed.

## NVIDIA for data centres

::: sortable
| Name | Memory | Bandwidth | FP16 dense | FP8 dense | FP4 dense | Power | How you get it | Good for |
|---|---|---|---|---|---|---|---|---|
| [A10](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a10/pdf/datasheet-new/nvidia-a10-datasheet.pdf) | 24 GB | 600 GB/s | 125 TF | none | none | 150 W | card | graphics, video, small models |
| [A10G](https://aws.amazon.com/ec2/instance-types/g5/) | 24 GB | - | - | - | - | - | rent only (AWS G5) | small models |
| [L4](https://www.nvidia.com/en-us/data-center/l4/) | 24 GB | 300 GB/s | 121 TF calc | 242 TF calc | none | 72 W | card | small models at low power |
| [L40S](https://www.nvidia.com/en-us/data-center/l40s/) | 48 GB | 864 GB/s | 362 TF | 733 TF | none | 350 W | card | middle models, LoRA, graphics |
| [RTX PRO 4500 Server](https://www.nvidia.com/en-us/data-center/rtx-pro-4500-blackwell-server-edition/) | 32 GB | 800 GB/s | 203 TF calc | 406 TF calc | 800 TF calc | 165 W | card | small and middle models |
| [RTX PRO 6000 Server](https://www.nvidia.com/en-us/data-center/rtx-pro-6000-blackwell-server-edition/) | 96 GB | 1,597 GB/s | 500 TF calc | 1,000 TF calc | 2,000 TF calc | 600 W | card | a 70B model in 4 or 8 bits |
| [A100 40 GB SXM](https://images.nvidia.com/aem-dam/en-zz/Solutions/data-center/nvidia-ampere-architecture-whitepaper.pdf) | 40 GB | 1,555 GB/s | 312 TF | none | none | 400 W | in a server | older, still useful for training |
| [A100 80 GB PCIe](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a100/pdf/nvidia-a100-datasheet-nvidia-us-2188504-web.pdf) | 80 GB | 1,935 GB/s | 312 TF | none | none | 300 W | card | training and serving in 16 bits |
| [A100 80 GB SXM](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a100/pdf/nvidia-a100-datasheet-nvidia-us-2188504-web.pdf) | 80 GB | 2,039 GB/s | 312 TF | none | none | 400 W | in a server | training and serving in 16 bits |
| [H100 PCIe](https://www.nvidia.com/content/dam/en-zz/Solutions/gtcs22/data-center/h100/PB-11133-001_v01.pdf) | 80 GB | 2,000 GB/s | - | - | - | 350 W | card | training and serving |
| [H100 NVL](https://www.nvidia.com/en-us/data-center/h100/) | 94 GB | 3,900 GB/s | 835 TF calc | 1,670 TF calc | none | 400 W | card | serving language models |
| [H100 SXM](https://www.nvidia.com/en-us/data-center/h100/) | 80 GB | 3,350 GB/s | 990 TF calc | 1,979 TF calc | none | 700 W | in a server | training and serving |
| [H200 NVL](https://www.nvidia.com/en-us/data-center/h200/) | 141 GB | 4,800 GB/s | 835 TF calc | 1,670 TF calc | none | 600 W | card | large models in air-cooled racks |
| [H200 SXM](https://www.nvidia.com/en-us/data-center/h200/) | 141 GB | 4,800 GB/s | 990 TF calc | 1,979 TF calc | none | 700 W | in a server | 70B in 8 bits with a long cache |
| [GH200, 96 GB](https://dam-cdn.nvd.orangelogic.com/AssetLink/tkno03fa645gb7f33w60rf200d330420.pdf) | 96 GB | 4,000 GB/s | 990 TF | 1,980 TF | none | 1,000 W | GPU and CPU in a server | models that spill into CPU memory |
| [GH200, 144 GB](https://dam-cdn.nvd.orangelogic.com/AssetLink/tkno03fa645gb7f33w60rf200d330420.pdf) | 144 GB | 4,900 GB/s | 990 TF | 1,980 TF | none | 1,000 W | GPU and CPU in a server | models that spill into CPU memory |
| [B200](https://dam-cdn.nvd.orangelogic.com/AssetLink/y441155802qub41q118b2852i557jem5.pdf) | 180 GB | 7,700 GB/s | 2,250 TF calc | 4,500 TF calc | 9,000 TF | 1,000 W | in a server | large models, heavy training |
| [B300](https://dam-cdn.nvd.orangelogic.com/AssetLink/gl2l4l4812s5fw0p614s6i8bv6mi3vx5.pdf) | 270 GB | 7,700 GB/s | 2,250 TF calc | 4,500 TF calc | 13,500 TF calc | 1,100 W | in a server | large models in FP8 or FP4 |
| [Rubin](https://www.nvidia.com/en-us/data-center/vera-rubin-nvl72/) | 288 GB | 19,200 GB/s | 4,000 TF | 17,500 TF | 35,000 TF | - | in a server or rack | the largest models |
:::

- **Card** fits a normal server. "In a server" means the SXM kind: it comes in machines with 4 or 8 GPUs, never alone. [The types explained](@nvidia-gpus).
- **RTX PRO Server cards**: NVIDIA's pages do not say whether their compute figures are sparse. They look sparse, because the workstation card of the same family is documented with half as much, so we halved them.
- **B200 and B300 memory**: NVIDIA's own pages disagree. B200 is 180 or 192 GB, B300 is 270 or 288 GB. Plan with the smaller number, as here.
- **B300** is weak at INT8 (whole numbers of 8 bits). Use FP8 or FP4 weights on it.
- **No FP8 on A10 and A100**: they have INT8 instead, 250 and 624 TOPS (million million whole-number sums a second).
- **A10G** is made for Amazon. No data sheet was found, so do not copy the numbers of the A10.
- **H100 PCIe**: the brief that was read gives no compute figures.
- **GH200** can also use up to 480 GB of slower CPU memory. Its power is for GPU and CPU together.
- **Rubin** was first announced with 22,000 GB/s. The current product page says 19,200. Power for one GPU is not listed.

## Whole racks and servers

::: sortable
| Name | GPUs | Memory | Bandwidth | FP16 dense | FP8 dense | FP4 dense | Power | How you get it | Good for |
|---|---|---|---|---|---|---|---|---|---|
| [GB200 NVL72](https://www.nvidia.com/en-us/data-center/gb200-nvl72.md) | 72 | 13,400 GB | 576,000 GB/s | 180 PF calc | 360 PF calc | 720 PF | - | whole rack, or rent | models of a trillion weights |
| [GB300 NVL72](https://www.nvidia.com/en-us/data-center/gb300-nvl72.md) | 72 | 20,000 GB | 576,000 GB/s | 180 PF calc | 360 PF calc | 1,080 PF | - | whole rack, or rent | the same, with longer texts |
| [Vera Rubin NVL72](https://www.nvidia.com/en-us/data-center/vera-rubin-nvl72/) | 72 | 20,700 GB | 1,400,000 GB/s | 288 PF | 1,260 PF | 2,520 PF | 227 kW | whole rack, or rent | trillion-weight models, many users |
| [HGX Rubin NVL8](https://dam-cdn.nvd.orangelogic.com/AssetLink/v5rf2icnf86o26e464tf6djn23r8ibhe.pdf) | 8 | 2,000 GB | 130,000 GB/s | 32 PF calc | 140 PF calc | 280 PF calc | - | server | one large model in one server |
| [AMD Helios](https://www.amd.com/en/products/accelerators/instinct/mi400.html) | 72 | 31,000 GB | 1,678,000 GB/s calc | 360 PF calc | 1,400 PF | 2,900 PF | - | whole rack | trillion-weight models |
| [Groq 3 LPX](https://nvidianews.nvidia.com/news/nvidia-groq-3-lpx-now-in-full-production-with-world-class-speed-for-agentic-ai) | - | - | - | - | 315 PF | - | - | whole rack, or rent | very fast tokens beside Vera Rubin |
| [Cerebras CS-4](https://www.cerebras.ai/cs4) | 3 | 132 GB | 129,600,000 GB/s | 375 PF calc | - | - | - | announced, whole rack | very fast tokens for one person |
:::

- In an NVL72 rack, 72 GPUs share such fast links that they work [like one very big GPU](@big-many-servers).
- **Rubin NVL8**: another NVIDIA page still shows 2.3 TB and 176 TB/s. Treat these figures as unsettled. The compute is 8 times one GPU.
- **Helios**: bandwidth and FP16 are 72 times one MI455X.
- **Groq 3 LPX**: the 315 PF comes from [a news site](https://tomshardware.com/pc-components/gpus/nvidia-removes-rubin-cpx-accelerators-from-its-roadmap-groq-3-lpus-take-center-stage-as-cpx-is-removed), not from NVIDIA, and that page does not say dense or sparse.
- **CS-4** has three wafer-size chips. Memory and compute come from [ServeTheHome](https://www.servethehome.com/cerebras-intros-faster-wse-3-turbo-processor-and-first-rack-scale-cs-4-system/). It is not confirmed that this system has shipped.

## For a desk

::: sortable
| Name | Memory | Bandwidth | FP16 dense | FP8 dense | FP4 dense | Power | How you get it | Good for |
|---|---|---|---|---|---|---|---|---|
| [RTX 3090](https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf) | 24 GB | 936 GB/s | 142 TF | none | none | 350 W | card, $1,499 at launch | up to about 32B in 4 bits |
| [RTX 4090](https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf) | 24 GB | 1,008 GB/s | 330 TF | 661 TF | none | 450 W | card, $1,599 at launch | up to about 32B in 4 bits |
| [RTX 5060 Ti 16 GB](https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5060-family/) | 16 GB | - | - | - | - | 180 W | card, $429 at launch | first steps, 8B to 14B |
| [RTX 5070 Ti](https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf) | 16 GB | 896 GB/s | 176 TF | 352 TF | 703 TF | 300 W | card, $749 at launch | 8B to 14B, quick |
| [RTX 5080](https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf) | 16 GB | 960 GB/s | 225 TF | 450 TF | 900 TF | 360 W | card, $999 at launch | 8B to 14B, quick |
| [RTX 5090](https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf) | 32 GB | 1,792 GB/s | 419 TF | 838 TF | 1,676 TF | 575 W | card, $1,999 at launch | about 32B in 4 bits, LoRA |
| [RTX PRO 6000 Workstation](https://www.nvidia.com/content/dam/en-zz/Solutions/design-visualization/quadro-product-literature/pdf/NVIDIA-RTX-Blackwell-PRO-GPU-Architecture-v1_1.pdf) | 96 GB | 1,792 GB/s | 504 TF | 1,008 TF | 2,015 TF | 600 W | card | 70B in 4 or 8 bits, LoRA |
| [RTX PRO 6000 Max-Q](https://www.nvidia.com/content/dam/en-zz/Solutions/design-visualization/quadro-product-literature/pdf/NVIDIA-RTX-Blackwell-PRO-GPU-Architecture-v1_1.pdf) | 96 GB | 1,792 GB/s | 439 TF | 878 TF | 1,756 TF | 300 W | card | the same at half the power |
| [DGX Spark](https://docs.nvidia.com/dgx/dgx-spark/hardware.html) | 128 GB | 273 GB/s | - | - | 500 TF calc | 240 W | small computer, $4,699 | large models with experts, slowly |
| [RX 7900 XTX](https://www.amd.com/en/products/graphics/desktops/radeon/7000-series/amd-radeon-rx-7900xtx.html) | 24 GB | 960 GB/s | 123 TF | - | - | 355 W | card | up to about 32B in 4 bits |
| [RX 9070 XT](https://www.amd.com/en/products/graphics/desktops/radeon/9000-series/amd-radeon-rx-9070xt.html) | 16 GB | 640 GB/s | 195 TF | - | - | 304 W | card, $599 at launch | 8B to 14B |
| [Radeon AI PRO R9700](https://www.amd.com/en/products/graphics/workstations/radeon-ai-pro/ai-9000-series/amd-radeon-ai-pro-r9700.html) | 32 GB | 640 GB/s | 191 TF | 383 TF | - | 300 W | card | about 32B in 4 bits |
| [Ryzen AI Max+ 395](https://www.amd.com/en/products/processors/laptop/ryzen/ai-300-series/amd-ryzen-ai-max-plus-395.html) | 128 GB | 256 GB/s | 60 TF | - | - | 120 W | laptop or small computer | large models with experts, slowly |
| [Arc Pro B60](https://download.intel.com/newsroom/2025/client-computing/Intel-Arc-Pro-B60-Data-Sheet.pdf) | 24 GB | 456 GB/s | - | - | - | 200 W | card | up to about 32B in 4 bits |
| [Arc Pro B70](https://www.intel.com/content/dam/www/central-libraries/us/en/documents/2026-03/datasheet-b70-gpu.pdf) | 32 GB | 608 GB/s | - | - | - | 290 W | card, from $949 | about 32B in 4 bits |
:::

- Launch prices are the ones that the maker stated for the United States. Today's shop price can be much higher, so check it. The $4,699 of the DGX Spark is NVIDIA's price since February 2026, up from $3,999.
- "AI TOPS" on a GeForce box is FP4 with sparsity, twice the dense number: an RTX 5090 shows 3,352. For the RTX 5060 Ti only such a number (759) was found.
- Some cards state INT8 (whole numbers of 8 bits) instead of FP8: 285 TOPS on the RTX 3090, 389 on the RX 9070 XT, 197 on the Arc B60 and 367 on the B70.
- **DGX Spark** and **Ryzen AI Max** share their memory between CPU and GPU. Much fits, but it is read slowly. For DGX Spark, NVIDIA gives only a sparse figure of up to 1 PF.
- Ryzen AI Max: 128 GB is the largest version. [Which one for you](@desk-gpus).

## Apple computers

::: sortable
| Name | Most memory | Bandwidth | Where | Good for |
|---|---|---|---|---|
| [M4 Pro](https://support.apple.com/en-us/121554) | 48 GB | 273 GB/s | MacBook Pro | 8B to 32B in 4 bits |
| [M4 Max](https://support.apple.com/en-us/121554) | 128 GB | 546 GB/s | MacBook Pro | 70B in 4 bits |
| [M5](https://support.apple.com/en-us/125405) | 32 GB | 153 GB/s | laptop | 8B in 4 bits |
| [M5 Pro](https://www.apple.com/newsroom/2026/03/apple-introduces-macbook-pro-with-all-new-m5-pro-and-m5-max/) | 64 GB | 307 GB/s | MacBook Pro | 8B to 32B in 4 bits |
| [M5 Max](https://support.apple.com/en-us/128107) | 128 GB | 614 GB/s | Mac Studio, from $2,499 | 70B in 4 bits |
| [M5 Ultra](https://support.apple.com/en-us/128107) | 512 GB | 1,200 GB/s | Mac Studio, from $5,499 | very large models with experts |
| [M6](https://support.apple.com/en-us/128108) | 32 GB | 170 GB/s | Mac mini | 8B in 4 bits |
:::

- CPU and GPU share this memory, so the system and your other programs need a part of it.
- M4 Max and M5 Max are also sold with less bandwidth: 410 and 460 GB/s. Apple gives no FP16 or FP8 figures on these pages.

## AMD for data centres

::: sortable
| Name | Memory | Bandwidth | FP16 dense | FP8 dense | FP4 dense | Power | How you get it | Good for |
|---|---|---|---|---|---|---|---|---|
| [MI300X](https://www.amd.com/en/products/accelerators/instinct/mi300/mi300x.html) | 192 GB | 5,300 GB/s | 1,300 TF | 2,610 TF | none | 750 W | in a server | 70B in 16 bits on one GPU |
| [MI325X](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/product-briefs/instinct-mi325x-datasheet.pdf) | 256 GB | 6,000 GB/s | 1,310 TF | 2,610 TF | none | 1,000 W | in a server | the same, with a longer cache |
| [MI350P](https://www.amd.com/en/products/accelerators/instinct/mi350/mi350p.html) | 144 GB | 4,000 GB/s | 1,150 TF | 2,300 TF | 4,600 TF | 600 W | card | large models in a normal server |
| [MI350X](https://www.amd.com/en/products/accelerators/instinct/mi350/mi350x.html) | 288 GB | 8,000 GB/s | 2,300 TF | 4,600 TF | 9,200 TF | 1,000 W | in a server | large models, training |
| [MI355X](https://www.amd.com/en/products/accelerators/instinct/mi350/mi355x.html) | 288 GB | 8,000 GB/s | 2,500 TF | 5,000 TF | 10,100 TF | 1,400 W | in a server | large models, training |
| [MI455X](https://www.amd.com/en/products/accelerators/instinct/mi400/mi455x.html) | 432 GB | 23,300 GB/s | 5,000 TF | 20,100 TF | 40,300 TF | - | in a rack | the largest models |
:::

- AMD's figures for these cards are dense, so never put them beside a sparse NVIDIA number.
- AMD said in November 2026 that MI455X was shipping in volume. Its power was not on the page.
- What works today with ROCm, AMD's answer to CUDA, is in [the AMD lesson](@amd-gpus).

## Other chips

::: sortable
| Name | Memory | Bandwidth | FP16 dense | FP8 dense | FP4 dense | Power | How you get it | Good for |
|---|---|---|---|---|---|---|---|---|
| [TPU v5e](https://docs.cloud.google.com/tpu/docs/v5e) | 17 GB calc | 819 GB/s | 197 TF | none | - | - | rent only (Google) | small models |
| [TPU v6e Trillium](https://docs.cloud.google.com/tpu/docs/v6e) | 32 GB | 1,638 GB/s | 918 TF | none | - | - | rent only (Google) | training and serving |
| [TPU v7 Ironwood](https://docs.cloud.google.com/tpu/docs/tpu7x) | 206 GB calc | 7,380 GB/s | 2,307 TF | 4,614 TF | - | - | rent only (Google) | large models, up to 9,216 chips |
| [TPU 8t](https://cloud.google.com/blog/products/compute/tpu-8t-and-tpu-8i-technical-deep-dive) | 216 GB | 6,528 GB/s | - | - | 12,600 TF | - | announced (Google) | training |
| [TPU 8i](https://cloud.google.com/blog/products/compute/tpu-8t-and-tpu-8i-technical-deep-dive) | 288 GB | 8,601 GB/s | - | - | 10,100 TF | - | announced (Google) | serving |
| [Inferentia2](https://aws.amazon.com/ai/machine-learning/inferentia/) | 32 GB | - | 190 TF | - | - | - | rent only (AWS) | serving small models |
| [Trainium2](https://aws.amazon.com/ai/machine-learning/trainium/) | 96 GB | 2,900 GB/s | 667 TF | 1,300 TF | - | - | rent only (AWS) | training and serving |
| [Trainium3](https://aws.amazon.com/ec2/instance-types/trn3/) | 144 GB | 4,900 GB/s | - | 2,520 TF | - | - | rent only (AWS) | large models, up to 144 chips |
| [Gaudi 3](https://cdrdv2-public.intel.com/817486/gaudi-3-ai-accelerator-white-paper.pdf) | 128 GB | 3,700 GB/s | 1,678 TF | 1,678 TF | - | 900 W | card or in a server | training and serving |
| [Crescent Island](https://www.servethehome.com/intel-crescent-island-160gb-to-480gb-lpddr5x-ai-gpu-at-hot-chips-2026/) | 160 GB | - | - | - | - | 350 W | shown, no date | serving |
| [Groq 3 chip](https://tomshardware.com/pc-components/gpus/nvidia-removes-rubin-cpx-accelerators-from-its-roadmap-groq-3-lpus-take-center-stage-as-cpx-is-removed) | 0.5 GB | - | - | 1,230 TF | - | - | in a rack | very fast tokens |
| [Cerebras WSE-3](https://www.servethehome.com/cerebras-intros-faster-wse-3-turbo-processor-and-first-rack-scale-cs-4-system/) | 44 GB | 21,000,000 GB/s | 62,500 TF calc | - | - | - | in a system, or rent | very fast tokens |
| [Cerebras WSE-3 Turbo](https://www.cerebras.ai/cs4) | 44 GB | 43,200,000 GB/s | 125,000 TF calc | - | - | - | in a system, or rent | very fast tokens |
:::

- **TPU**: Google does not say dense or sparse. v5e and Trillium have INT8 instead of FP8: 393 and 1,836 TOPS. Google gives the memory of v5e and Ironwood as 16 and 192 GiB. 8t and 8i were "coming soon" on a page copy of October 2026.
- **Trainium**: an inference version, Trainium3SR, was in limited preview in December 2026. Trainium4 is expected in the second half of 2027.
- **Crescent Island** and the **Groq 3 chip** come from news sites, not from the makers.
- **Cerebras** makes one chip out of a whole silicon wafer. Its compute is published sparse and is halved here. The memory sits on the chip itself, which is why the bandwidth is so high and the size so small.
- [What each of them is for](@other-chips), and what software it needs.

## What to do with this table

1. Work out the memory you need in [Will it fit](@will-it-fit) or with [the calculator](@calculators).
2. Take the chips with enough memory, and sort them by bandwidth.
3. Look up what they cost by the hour in the [provider table](@provider-table).
4. Compare with the [job by job advice](@which-gpu).
