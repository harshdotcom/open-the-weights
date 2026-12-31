---
title: NVIDIA's server GPUs, from small to rack
lead: "Every NVIDIA GPU you will meet at a cloud provider, with its real numbers and the job it suits. After this, a name like H200 or L40S tells you something."
docs: NVIDIA H200 | https://www.nvidia.com/en-us/data-center/h200/; NVIDIA L4 | https://www.nvidia.com/en-us/data-center/l4/; Vera Rubin NVL72 | https://www.nvidia.com/en-us/data-center/vera-rubin-nvl72/
---
::: strip
```fig h=340 alt="A map of nine NVIDIA GPUs: memory to the right, memory speed upwards. L4 is at the bottom left, Rubin at the top right."
const pts = [['L4', 24, 300, 9, -6], ['L40S', 48, 864, 10, 12], ['RTX PRO 6000', 96, 1597, 10, 8], ['A100', 80, 2039, -10, 6, 'end'], ['H100', 80, 3350, -10, -4, 'end'], ['H200', 141, 4800, -10, -3, 'end'], ['B200', 180, 7700, -10, 4, 'end'], ['B300', 270, 7700, 0, 22], ['Rubin', 288, 19200, -10, 4, 'end']];
const g = plot(56, 40, 284, 240, [{p:[[0, 200], [310, 200]], c:'line', sw:1}], {ylog:true, x0:0, x1:310, y0:200, y1:25000, xt:[[0,'0'],[100,'100'],[200,'200'],[300,'300']], yt:[[300,'0.3'],[1000,'1'],[3000,'3'],[10000,'10'],[20000,'20']], xl:'memory, GB', yl:'memory speed, TB/s'});
pts.forEach(([n, x, y, dx, dy, a]) => { const q = g.at(x, y); dot(q[0], q[1], 5.5, 'neg'); t(q[0] + dx, q[1] + dy, n, {a: a ?? (dx > 0 ? 'start' : 'middle'), size:13.5}); });
```
To the right: larger models fit. Upwards: each person gets tokens faster. The scale on the left grows by multiplying.

```fig h=340 alt="Three ways to get a GPU: one card, a board of eight, a rack of 72."
box(30, 26, 84, 34, '', {fill:'card'}); path('M40 35h40v16h-40z', {fill:'pos'}); t(140, 40, 'one card', {a:'start', b:true}); t(140, 58, 'fits a normal server', {a:'start', size:14, c:'soft'});
box(30, 90, 84, 62, '', {fill:'card'}); for (let i = 0; i < 8; i++) path(`M${38 + (i % 4) * 18} ${100 + Math.floor(i / 4) * 23}h14v18h-14z`, {fill:'pos'}); t(140, 116, 'a board of 4 or 8 (SXM)', {a:'start', b:true}); t(140, 134, 'joined by NVLink', {a:'start', size:14, c:'soft'});
box(34, 176, 76, 148, '', {fill:'card'}); for (let i = 0; i < 72; i++) path(`M${40 + (i % 4) * 16.5} ${182 + Math.floor(i / 4) * 7.6}h14v5.6h-14z`, {fill:'pos'}); t(140, 236, 'a rack of 72 (NVL72)', {a:'start', b:true}); t(140, 254, 'all 72 joined by NVLink,\ncooled with liquid', {a:'start', size:14, c:'soft'});
```
The same family is sold in three shapes. You buy a card. A board or a rack you usually rent.
:::

## Read the name

The first letter tells the generation: **A** for Ampere (2020), **H** for Hopper (2022), **B** for Blackwell (announced in 2024) and now **Rubin** (2026). L4 and L40S belong to the years of Hopper, but are made for smaller servers. A larger number in the same letter usually means more or faster memory, not a new kind of chip: the H200 calculates exactly as fast as the H100.

In the tables, compute is **dense**. A star means: worked out as half of a figure that NVIDIA states with sparsity. Read on 31 December 2026, and each name leads to NVIDIA's page.

## Cards for a normal server

| Card | Memory | Speed of memory | FP8 | Power | Suits |
|---|---|---|---|---|---|
| [L4](https://www.nvidia.com/en-us/data-center/l4/) | 24 GB | 300 GB/s | 242 TF* | 72 W | small models up to about 14B, all day, little power |
| [A10](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a10/pdf/datasheet-new/nvidia-a10-datasheet.pdf) | 24 GB | 600 GB/s | none (INT8 250 TOPS) | 150 W | small models on an older machine |
| [RTX PRO 4500 Server](https://www.nvidia.com/en-us/data-center/rtx-pro-4500-blackwell-server-edition/) | 32 GB | 800 GB/s | about 406 TF† | 165 W | the step up from the L4 |
| [L40S](https://www.nvidia.com/en-us/data-center/l40s/) | 48 GB | 864 GB/s | 733 TF | 350 W | 30B models in 8-bit, fine-tuning small models |
| [RTX PRO 6000 Server](https://www.nvidia.com/en-us/data-center/rtx-pro-6000-blackwell-server-edition/) | 96 GB | 1,597 GB/s | about 1,000 TF† | up to 600 W | a 70B model in 4 or 8 bits on one card |
| [H100 NVL](https://www.nvidia.com/en-us/data-center/h100/) | 94 GB | 3,900 GB/s | 1,670 TF* | 350 to 400 W | the same, more than twice as fast to read |
| [H200 NVL](https://www.nvidia.com/en-us/data-center/h200/) | 141 GB | 4,800 GB/s | 1,670 TF* | up to 600 W | larger models in air-cooled servers |

† NVIDIA's page doesn't say whether its figure (811 TF, 2 PF) is dense. It looks like the sparse one, so we halved it.

## Boards of 4 or 8, for large models and training

| GPU | Memory | Speed of memory | FP8 | NVLink | Power | Suits |
|---|---|---|---|---|---|---|
| [A100 80 GB](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a100/pdf/nvidia-a100-datasheet-nvidia-us-2188504-web.pdf) | 80 GB | 2,039 GB/s | none (INT8 624 TOPS) | 600 GB/s | 400 W | fine-tuning in 16-bit on an older GPU |
| [H100](https://www.nvidia.com/en-us/data-center/h100/) | 80 GB | 3,350 GB/s | 1,979 TF* | 900 GB/s | up to 700 W | training, and serving up to about 70B |
| [H200](https://www.nvidia.com/en-us/data-center/h200/) | 141 GB | 4,800 GB/s | 1,979 TF* | 900 GB/s | up to 700 W | serving: more room for caches |
| [B200](https://dam-cdn.nvd.orangelogic.com/AssetLink/y441155802qub41q118b2852i557jem5.pdf) | 180 GB | 7,700 GB/s | 4,500 TF* | 1,800 GB/s | up to 1,000 W | large training runs, models of hundreds of billions |
| [B300](https://nvidia.com/en-us/data-center/hgx/?amp=) | 270 GB | 7,700 GB/s | 4,500 TF* | 1,800 GB/s | 1,100 W | very large models, long context |
| [Rubin](https://www.nvidia.com/en-us/data-center/vera-rubin-nvl72/) | 288 GB | 19,200 GB/s | 17,500 TF | 3,000 GB/s | not stated | the largest models for very many people |

NVIDIA's own pages name 180 or 192 GB for the B200, and 270 or 288 GB for the B300. We use the smaller number.

::: predict A B300 has half as much memory again as a B200. Does one person get tokens faster on it?
```python run
gpus = {"H100": (80, 3350), "H200": (141, 4800), "B200": (180, 7700),
        "B300": (270, 7700), "Rubin": (288, 19200)}
weights = 70                             # GB: a dense 70B model in 8-bit

for name, (memory, speed) in gpus.items():
    print(f"{name:6} room for caches {memory - weights:4} GB,"
          f"  at most {speed / weights:4.0f} tokens a second")
```
---
No. Both read at 7,700 GB a second. The B300 holds more people, longer texts or a bigger model. (The table is the simple [speed limit](@speed-limit) on paper, for one person.)
:::

## Racks

An NVL72 rack holds 72 GPUs that all reach each other through NVLink. A program can treat them almost like one enormous GPU.

| Rack | Memory | Speed of memory | FP4, dense |
|---|---|---|---|
| [GB200 NVL72](https://www.nvidia.com/en-us/data-center/gb200-nvl72.md) | 13.4 TB | 576 TB/s | 720 PF |
| [GB300 NVL72](https://www.nvidia.com/en-us/data-center/gb300-nvl72.md) | 20 TB | up to 576 TB/s | 1,080 PF |
| [Vera Rubin NVL72](https://www.nvidia.com/en-us/data-center/vera-rubin-nvl72/) | 20.7 TB | 1,400 TB/s | 2,520 PF |

They suit models of a trillion weights and more. NVIDIA reported in November 2026 that the Rubin racks had begun to ship.

## What six years changed

```python run hl=5
a100  = dict(memory=80, bandwidth=2039, maths_fp16=312)
rubin = dict(memory=288, bandwidth=19200, maths_fp16=4000)
for part in a100:
    times = rubin[part] / a100[part]
    print(f"{part:10} {a100[part]:5} -> {rubin[part]:5}   x {times:.1f}")
```

```fig h=236 alt="Three lines from A100 to Rubin. Compute grows 12.8 times, memory speed 9.4 times, memory size 3.6 times."
const X = [0, 1, 2, 3, 4], s = (a, c, label) => ({p: X.map(i => [i, a[i] / a[0]]), c, label, dots:true, la:'start', lx:10, ly:4});
plot(44, 24, 204, 164, [s([312, 990, 990, 2250, 4000], 'pos', 'maths, FP16'), s([2039, 3350, 4800, 7700, 19200], 'neg', 'memory speed'), s([80, 80, 141, 180, 288], 'sand', 'memory size')], {x0:0, x1:4, y0:0, y1:14, xt:[[0,'A100'],[1,'H100'],[2,'H200'],[3,'B200'],[4,'Rubin']], yt:[[1,'1x'],[5,'5x'],[10,'10x']]});
```

Maths grew fastest and memory size slowest. That is why people work so hard on [fewer bits](@fewer-bits) and on [small caches](@shared-heads): they save the part that grows slowest.

::: trap INT8 on a B300
You might reuse your INT8 files on the newest board. But eight B300 are listed with 3 POPS for INT8, eight B200 with [72](https://nvidia.com/en-us/data-center/hgx/?amp=). That is less than a twentieth. The strength of the B300 is FP4 (13.5 PF dense for each GPU, against 9). On it, use FP8 or [NVFP4](@quant-formats) weights.
:::

::: note Say which H100
"H100" can be the board GPU (SXM, 80 GB, 3,350 GB/s), the newer card for language models (NVL, 94 GB, 3,900 GB/s) or an [older PCIe card](https://www.nvidia.com/content/dam/en-zz/Solutions/gtcs22/data-center/h100/PB-11133-001_v01.pdf) (80 GB, 2,000 GB/s). If a price list says only H100, ask which one.
:::

::: exercise Pick for a school
A school wants a 32B model in 8-bit (32 GB of weights) on its own server for about ten people. There is room for one card, and it may draw 400 W at most. Which card, and what is the paper speed for one person?
---
The RTX PRO 4500 has 32 GB: the weights alone fill it. The L40S has 48 GB and 350 W, so 16 GB remain for caches. The RTX PRO 6000 has more room, but can draw up to 600 W. The H100 NVL would be faster and also stays within 400 W, but it is a much dearer class: rented, an H100 costs about [three times as much](@provider-prices) as an L40S.

```python run
for card, speed in [("L40S", 864), ("H100 NVL", 3900)]:
    print(f"{card:9} at most {speed / 32:.0f} tokens a second for one person")
```
27 a second is faster than people read. Ten people together get more in total, because [they share each reading of the weights](@batching).
:::

::: quiz You rent a GPU to fine-tune in 16-bit and don't need FP8. The model and its training fit in 80 GB. Which older GPU deserves a look at its price?
- [ ] L4
- [x] A100 80 GB
- [ ] B300
---
The A100 has no FP8, but that doesn't matter for training in 16-bit. It has 80 GB and fast memory. The L4 has too little memory, and with a B300 you would pay for 270 GB that you don't use. Compare the price for the whole job, not for the hour: an H100 may finish sooner.
:::

::: recap
- L4, L40S and RTX PRO are cards for normal servers. SXM GPUs come on boards of 4 or 8, and 72 GPUs in an NVL72 rack.
- H200 is an H100 with more and faster memory. B300 is a B200 with more memory at the same speed.
- FP8 needs L4, L40S, H100 or newer. FP4 needs Blackwell or newer.
- Compute has grown much faster than memory size.
:::
