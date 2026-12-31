---
title: Four numbers on a data sheet
lead: "Read any GPU page in one minute: which four numbers count for a language model, and which big number on the box you should cut in half."
docs: NVIDIA H100 | https://www.nvidia.com/en-us/data-center/h100/; RTX Blackwell architecture (PDF) | https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf; NVIDIA B200 data sheet (PDF) | https://dam-cdn.nvd.orangelogic.com/AssetLink/y441155802qub41q118b2852i557jem5.pdf
---
::: strip
```fig h=280 alt="A data sheet of the H100 with four rows marked: memory, bandwidth, FP8 and power."
box(30, 14, 300, 252, '', {fill:'card'}); t(46, 42, 'H100 SXM', {a:'start', b:true, size:17});
[['FP8', '3,958 teraFLOPS*', 1], ['FP16', '1,979 teraFLOPS*', 0], ['GPU memory', '80 GB', 1], ['Bandwidth', '3.35 TB/s', 1], ['Power', 'up to 700 W', 1]].forEach(([a, b, on], i) => { const y = 72 + i * 34; if (on) path(`M40 ${y - 19}h280v28h-280z`, {c:'hot', fill:'n', line:true, sw:1.6}); t(50, y, a, {a:'start', c: on ? 'ink' : 'soft', size:15}); t(312, y, b, {a:'end', mono:true, size:14, c: on ? 'ink' : 'soft'}); });
t(312, 246, '* with sparsity', {a:'end', size:13, c:'pos'});
```
The lines that matter, from NVIDIA's page for the H100. The star is the smallest thing on the sheet and changes the largest number.

```fig h=280 alt="FP8 of an H100: 3958 on the sheet, 1979 for normal numbers."
t(180, 28, 'FP8, in teraFLOPS', {size:15, c:'soft'});
bars(14, 46, [['on the sheet', 3958, 'soft'], ['for a model', 1979, 'pos']], {w:170, lw:104, rh:48, fmt:v => v.toLocaleString('en')});
line(118 + 85, 146, 118 + 85, 162, {c:'hot', sw:2}); t(203, 184, 'half', {c:'hot', b:true}); t(180, 220, 'the sheet assumes that half of\nall numbers are zero', {size:14, c:'soft'});
```
"With sparsity" means the maker counts multiplications with zero that the chip can skip. Your weights are not half zero, so take the **dense** number.
:::

## The four numbers

| Number | Unit | What it decides for you |
|---|---|---|
| Memory | GB | which model fits at all, and how many people at once |
| Memory bandwidth | GB/s or TB/s | how fast one person gets tokens |
| Compute at your precision | TF or PF, dense | how fast prompts are read, and how fast you can train |
| Power | W | your cable, your cooling, your electricity bill |

Look at them **in this order**. If the model does not fit, the other three do not matter. If it fits, the bandwidth sets the [speed limit for writing](@speed-limit). The compute number counts for long prompts, for many people together, and for training.

A teraFLOPS (TF) is a trillion operations a second on numbers with a decimal point. A petaFLOPS (PF) is a thousand TF. **TOPS** is the same count for whole numbers (INT8).

## At which precision?

A GPU has a different speed for each [number format](@number-formats). Halve the bits and the speed about doubles, but only if the chip knows the format. The dense figures, half of the stated ones where the maker counts sparsity:

| | FP16 | FP8 | FP4 |
|---|---|---|---|
| A100 (2020) | 312 TF | not supported | not supported |
| H100 (2022) | 990 TF | 1,979 TF | not supported |
| B200 (2024) | 2,250 TF | 4,500 TF | 9,000 TF |

A chip without FP4 can still **hold** a 4-bit model. It unpacks the weights to 16 bits before each multiplication. You save memory and reading time, not calculating time.

::: trap Two boxes, two kinds of AI TOPS
An RTX 5090 is sold with 3,352 "AI TOPS", an RTX 4090 with 1,321. That looks two and a half times as fast. But the first is counted in FP4 and the second in 8-bit numbers, both with sparsity. Compare the same thing on both sides:
:::

```python run type hl=8-10
cards = {                      # box number, then dense TF from NVIDIA's PDF
    "RTX 4090": dict(box=1321, FP16=330, FP8=661, GBs=1008),
    "RTX 5090": dict(box=3352, FP16=419, FP8=838, GBs=1792),
}
old, new = cards["RTX 4090"], cards["RTX 5090"]

for what in old:
    print(f"{what:5} {old[what]:5} -> {new[what]:5}"
          f"   {new[what] / old[what]:.2f} times")
```

The real gain in calculating is 1.27 times. The gain in memory speed is 1.78 times, and that is the one you feel in a chat. The box number says neither.

::: hand Put two sheets on one scale
Sheet A, a B200: "FP4: 18 petaFLOPS, with sparsity". Sheet B, an AMD MI355X: "MXFP4: 10.1 petaFLOPS", dense. Which chip calculates faster in 4 bits?
---
18 ÷ 2 = 9 PF dense for the B200, against 10.1 PF for the MI355X. On paper the AMD chip is a little ahead, though its sheet shows the smaller number. A paper peak is still only a peak. What you get depends on the software, which is the subject of [the AMD lesson](@amd-gpus).
:::

## Small print that costs memory

- **GB and GiB.** Makers count 24 GB as 24 billion bytes or as 24 × 1,073,741,824. A cloud may list less than the box: AWS shows [22 GiB](https://docs.aws.amazon.com/ec2/latest/instancetypes/ac.html) for its 24 GB cards. Plan with what the program can really use.
- **Two numbers for one chip.** NVIDIA's pages give the B200 180 GB in one place and 192 GB in another. Plan with the smaller one.
- **"Up to".** Bandwidth, power and compute are the best case of the best version.

::: exercise Which card does more for each watt?
Use bandwidth and FP16. L4: 300 GB/s, 121 TF, 72 W. RTX 5090: 1,792 GB/s, 419 TF, 575 W. H100: 3,350 GB/s, 990 TF, 700 W.
---
```python run
for name, gb, tf, watt in [("L4", 300, 121, 72),
                           ("RTX 5090", 1792, 419, 575),
                           ("H100", 3350, 990, 700)]:
    print(f"{name:9} {gb / watt:.1f} GB/s and {tf / watt:.2f} TF per watt")
```
The small L4 beats the fast gaming card on both. That is what it is made for: a server that runs all day. The gaming card is much faster in total, and pays for its speed in heat.
:::

::: quiz One person wants to chat with a 14B model at home. Two cards both hold it. Which line of the sheets decides who sees faster text?
- [ ] The number of AI TOPS
- [ ] The compute in FP16
- [x] The memory bandwidth
---
For one person each token needs one trip through all the weights, and the sums are done [long before the next weights arrive](@inside-gpu). A higher compute number would mostly wait.
:::

::: recap
- Read memory first, then bandwidth, then compute at your precision, then power.
- "With sparsity" means divide by two. AMD's FP8 and FP4 headlines are already dense.
- Never compare FP4 of one chip with FP8 of another.
- Plan with the smaller number when a maker gives two.

The figures were read on 31 December 2026. All of them stand side by side in the [GPU table](@gpu-table).
:::
