---
title: From the job to the GPU
lead: "Start with what you want to do, not with a GPU. Three questions and one small program lead you to a short list, for six jobs from a first try at home to a model of a trillion weights."
docs: vLLM parallelism and scaling | https://docs.vllm.ai/en/stable/serving/parallelism_scaling/; NVIDIA MIG supported GPUs | https://docs.nvidia.com/datacenter/tesla/mig-user-guide/latest/supported-gpus.html
---
::: strip
```fig h=330 alt="Three questions from top to bottom: does it fit, is it fast enough, does the software run. Each no leads to another GPU."
const q = [['Does it all fit?', 'weights + caches + room', 'more memory,\nfewer bits'], ['Fast enough for one person?', 'memory speed / GB per token', 'faster memory,\nor experts'], ['Does your software run on it?', 'CUDA, ROCm, other', 'another maker']];
q.forEach(([a, b, c], i) => { const y = 20 + i * 88, r = box(14, y, 216, 58, a, {sub:b, fill:'card'}); arrow([232, y + 29], [256, y + 29], {c:'pos'}); t(244, y + 20, 'no', {size:13, c:'pos'}); t(262, y + 26 + (c.includes('\n') ? 0 : 8), c, {a:'start', size:13, c:'soft'}); arrow([122, y + 60], [122, y + 86], {c:'neg'}); t(132, y + 77, 'yes', {a:'start', size:13, c:'neg'}); });
box(52, 284, 140, 34, 'compare prices', {fill:'hot'});
```
The price comes last. A cheap GPU that fails one of the three questions is not cheap.

```fig h=330 alt="A ladder of memory sizes from 16 GB to 20000 GB, each step with the GPUs that have it."
const S = [[16, 'one 16 GB card'], [32, 'RTX 3090 to 5090'], [48, 'L40S'], [96, 'RTX PRO 6000, H100'], [192, 'H200, B200, MI300X'], [288, 'B300, MI355X, Rubin'], [2304, 'a board of eight'], [20000, 'a rack of 72']];
S.forEach(([g, l], i) => { const y = 34 + i * 36, W = 126 * (Math.log10(g) - 1) / (Math.log10(20000) - 1); path(`M66 ${y}h${W}v22h${-W}z`, {fill: 'neg'}); t(58, y + 16, g >= 1000 ? (g === 2304 ? '2.3 TB' : '20 TB') : `${g} GB`, {a:'end', size:13, mono:true}); t(66 + W + 8, y + 16, l, {a:'start', size:13}); });
t(180, 20, 'up to this much memory', {size:14, c:'soft'});
```
The ladder of sizes. Find the step where your sum fits, and look at the GPUs beside it. (Each bar grows by multiplying.)
:::

## Three questions

1. **Does it all fit?** Weights, caches and working room, [as in the sum](@will-it-fit). This decides the step on the ladder.
2. **Is it fast enough for one person?** Memory speed divided by the bytes that one token reads. Aim for a paper limit of about twice what you want, since real speed is lower. That factor is our rule of thumb.
3. **Does your software run on it?** The number format counts as well: FP8 needs an L4, L40S, RTX 4090, H100 or newer, FP4 a Blackwell card or an AMD MI350 or newer. On an A100 or RTX 3090 use INT8.

Let a program do the first two.

```python run type hl=10-11
GPUS = [("16 GB card (5070 Ti)", 16, 896), ("L4", 24, 300),
        ("RTX 3090", 24, 936), ("RTX 5090", 32, 1792), ("L40S", 48, 864),
        ("RTX PRO 6000", 96, 1597), ("H100", 80, 3350), ("H200", 141, 4800),
        ("MI300X", 192, 5300), ("B200", 180, 7700), ("MI355X", 288, 8000),
        ("8 x H200", 1128, 38400), ("8 x B200", 1440, 61600),
        ("8 x B300", 2160, 61600), ("8 x MI355X", 2304, 64000)]

def shortlist(job, weights, per_token, caches, want):
    need = weights + caches + max(1, 0.08 * weights)
    good = [name for name, memory, speed in sorted(GPUS, key=lambda g: g[1])
            if need < 0.92 * memory and speed / per_token > 2 * want]
    print(f"{job:22} {need:5.0f} GB: {', '.join(good[:3])}")

#          job                    weights  per token  caches  tokens/s
shortlist("8B, one learner",         4.6,      4.6,     1.2,   10)
shortlist("32B, one person",        18.0,     18.0,     2.1,   15)
shortlist("8B, 50 people",           8.2,      8.2,    30.2,   15)
shortlist("70B, 20 people",         70.0,     70.0,    53.7,   15)
shortlist("2.8T experts, 50",     1560.0,     58.0,   175.5,   30)
```

The caches are worked out for 8,192 tokens a person, 4,096 for the bot with 50 people, and 32,768 for the largest model. The program keeps 8% of each GPU free, and shows only the three smallest that pass. The sum treats eight GPUs as one, which is kinder than real life. Look at the second line: the L4 has 24 GB as well, but it is missing from the list, because it reads too slowly for a 32B model.

## Six jobs, six answers

| The job | Start here | Why |
|---|---|---|
| Learn at home, 8B models | a 16 GB card, or a [free notebook](@rent-first-gpu) first | 4.6 GB of weights and a little cache |
| One person, about 30B in 4 bits | 24 to 32 GB: RTX 3090, 4090, 5090, Arc Pro B70 | 18 GB plus a long text |
| A support bot, 8B, 50 people at once | L40S, or RTX PRO 6000 to grow | the caches need more than the model |
| An office, dense 70B, 20 people | H200 or MI300X | 8-bit weights plus 54 GB of caches |
| Fine-tune 8B to 30B with LoRA | 24 GB with [QLoRA](@qlora) for 8B, 48 to 96 GB for more comfort | the frozen weights and the training need room |
| A trillion weights and many people | a board of 8 B300 or MI355X, then [racks](@big-many-servers) | the weights alone fill hundreds of GB |

A seventh answer is often the right one: **no GPU**. For a few thousand questions a day, an API may cost less than any GPU that you rent. [Part 8 does that sum](@api-rent-own).

::: idea One GPU as long as you can
If the model fits on one GPU, use one. vLLM's documentation gives the same advice. Two GPUs bring links, cutting and new ways to fail.
:::

## Two special wishes

**Share one GPU between teams.** Some GPUs can be cut in separate pieces, each with its own memory (MIG). NVIDIA's list has the A100, H100, H200, B200, B300 and the RTX PRO 4500 and 6000. It doesn't have the L4, L40S or any gaming card. More in [Share one GPU](@share-gpu).

**The fastest answer for one person.** Chips with [memory on the chip](@other-chips) win here, and you use them through an API.

::: trap Buying for the largest dream
People often buy for the one huge model that they might try some day, and then run an 8B model on it for a year. Choose for the job that you have this month. A rented GPU can change every hour.
:::

::: exercise An assistant in ten Indian languages
Sarvam-30b has 32 billion weights and uses 2.4 billion for each token. In 8 bits that is 32 GB. One token of cache takes 19 KB. You expect 20 people with 8,192 tokens each. Which is the smallest single GPU on our list, and what is its paper speed for one person?
---
```python run
caches = 20 * 8192 * 19 * 1024 / 1e9
need = 32 + 0.08 * 32 + caches
print(f"caches {caches:.1f} GB, together {need:.1f} GB")
for name, memory, speed in [("RTX 5090", 32, 1792), ("L40S", 48, 864)]:
    fits = "fits" if need < 0.92 * memory else "does not fit"
    print(f"{name:9} {fits}, at most {speed / 2.4:.0f} tokens a second")
```
The L40S. It is slower than the RTX 5090, but this model reads so little for each token that speed is no problem. A dense model of the same size would get 27 tokens a second on it.
:::

::: quiz A bot runs on an L40S. Each person gets text fast enough, but with more than 40 people new ones have to wait for a place. What helps most?
- [ ] A GPU with the same memory and more teraFLOPS
- [x] More memory for caches, or a shorter text for each person
- [ ] A faster link between processor and GPU
---
People wait because no cache fits any more. More memory, fewer tokens for each, or a second copy of the server gives new places. Before you change the GPU, [measure](@find-bottleneck) that this is really the reason.
:::

::: recap
- First fit, then speed for one person, then software, then price.
- Many people need cache memory, one impatient person needs fast memory.
- Mixture-of-experts models turn slow GPUs into quick ones, if everything fits.
- Stay on one GPU as long as you can, and rent before you buy.
:::
