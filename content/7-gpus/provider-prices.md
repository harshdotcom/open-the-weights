---
title: One GPU, many prices
lead: "An hour of an H100 costs from $2.70 to $11.68. You will see who asks what, why, and how a plan can halve the price."
docs: Runpod prices | https://www.runpod.io/pricing; AWS Capacity Block prices | https://aws.amazon.com/ec2/capacityblocks/pricing/; Google Cloud prices for GPU machines | https://cloud.google.com/products/compute/pricing/accelerator-optimized
---
::: strip
```fig h=350 alt="Dollars for one hour of one H100 at eleven offers, from 2.70 to 11.68."
t(180, 24, 'one H100, one hour, in dollars', {b:true});
bars(4, 40, [['Hyperstack PCIe', 2.70, 'neg'], ['Runpod PCIe', 2.89, 'neg'], ['Hyperstack SXM', 3.84, 'pos'], ['Together', 3.99, 'pos'], ['Runpod SXM', 4.39, 'pos'], ['Nebius', 4.50, 'pos'], ['Crusoe', 4.50, 'pos'], ['Lambda', 4.59, 'pos'], ['AWS, booked', 5.97, 'pos'], ['CoreWeave', 8.07, 'pos'], ['Google Cloud', 11.68, 'pos']], {w:160, lw:132, rh:27.5, fmt: v => v.toFixed(2), size:13.5});
```
One kind of GPU, eleven offers. The first two are for the PCIe card, which is slower than the SXM version.

```fig h=350 alt="One H100 at Google Cloud under five plans: on demand 11.68, one year 8.03, spot 5.70, three years 5.08, flex-start 5.04 dollars."
t(180, 24, 'same company, five plans', {b:true});
bars(4, 60, [['on demand', 11.68, 'pos'], ['1 year', 8.03, 'neg'], ['spot', 5.70, 'hot'], ['3 years', 5.08, 'neg'], ['flex-start', 5.04, 'neg']], {w:170, lw:112, rh:44, fmt: v => v.toFixed(2), size:14.5});
t(180, 308, 'spot is cheap because\nthey may take it back', {size:14, c:'hot'});
```
Google's price for one of 8 H100 GPUs. What you promise, or what you accept, changes the price more than the name of the company.
:::

## Read the date first

GPU prices move every month. Everything here was read on 31 December 2026 on the providers' own pages, in US dollars and before tax. The reading tool often got a stored copy of a page, one day to two months old. **Google's prices come from a copy of 27 October 2026.** Look again before you pay.

Dollars for one GPU for one hour, on demand:

| Provider | L4 | L40S | A100 80 GB | H100 | H200 | B200 |
|---|---|---|---|---|---|---|
| [Runpod](https://www.runpod.io/pricing) | 0.69 | 1.09 | 2.09 PCIe, 2.19 SXM | 2.89 PCIe, 4.39 SXM | 5.29 | 8.99 |
| [Hyperstack](https://www.hyperstack.cloud/gpu-pricing) | | | 1.40 to 1.75 | 2.70 PCIe, 3.84 SXM | 5.00 | 7.00 |
| [Together](https://www.together.ai/pricing), clusters | | | | 3.99 | 5.99 | 9.29 |
| [Nebius](https://nebius.com/prices) | | from 1.55 | | 4.50 | 5.40 | 8.50 |
| [Crusoe](https://www.crusoe.ai/cloud/pricing) (1) | | 1.50 | 2.00 PCIe, 2.30 SXM | 4.50 | 5.40 | 8.50 |
| [Lambda](https://lambda.com/pricing) | | | 3.19 | 4.59 | | 7.69 |
| [CoreWeave](https://www.coreweave.com/pricing) (2) | | 3.30 | 4.24 | 8.07 | 8.14 | 14.38 |
| [Google Cloud](https://cloud.google.com/products/compute/pricing/accelerator-optimized) (2, 3) | 0.71 | | 5.07 | 11.68 | 10.60 | |
| [AWS](https://aws.amazon.com/ec2/capacityblocks/pricing/), booked block | | | | 5.97 | 6.87 or 7.90 | 14.21 |

(1) Crusoe's page lists the names and the prices apart. We matched them by their order. (2) The price is that of a server with 8 GPUs, divided by 8, and you must take the whole server. At Google this holds for the H100 and H200 only. (3) Copy of October 2026.

**Not in the table:** the on-demand prices of AWS, and all GPU prices of Azure and Oracle. Their pages did not show them to our reader. At Vast.ai each owner sets the price, and we could not read those either. An RTX 4090 or 5090 costs $0.89 or $1.39 at Runpod.

## Why the same chip has so many prices

- **PCIe or SXM.** The PCIe card has slower memory and slower [links](@links).
- **What stands around it.** Large clouds sell fast networks, support, many regions and certificates in the same hour.
- **How many you must take.** One GPU by the second is another product than 8 GPUs with a fast network.
- **What you promise.** This is the largest lever, and you hold it.

| Plan | In plain words | Can they take it away? |
|---|---|---|
| On demand | Pay while it runs, stop when you like | No, but there may be none free when you ask |
| Spot, or preemptible | Left-over machines, much cheaper | Yes. AWS warns you 2 minutes before, Azure 30 seconds |
| Reserved, or committed | Promise one or three years, pay less | No, but you pay even when it stands idle |
| Capacity block | Book fixed days, like a hotel, and pay in advance | No, until the end date |
| Flex-start (Google) | Wait in a queue, then run for up to 7 days | No |

Some plans in numbers, for one H100: Together asks $3.99 on demand, $3.69 for a promise of 3 to 30 days, and $2.00 if they may take it back. CoreWeave asks $8.07 on demand and $2.78 for spot. Runpod's pages disagree about whether it still sells spot, so look in its console.

::: trap A discount is not a machine
On AWS, a Reserved Instance is a discount on the bill. AWS says so itself: it is not a machine that waits for you. If you must have 8 GPUs on Monday, you need a capacity block, or a contract that names the machines. A capacity block cannot be cancelled.
:::

## The cheapest hour is not the cheapest token

When a model writes, it [reads its weights from memory](@speed-limit) again and again. So a fair question is: how much memory traffic do I get for one dollar? Take one company, so that only the GPU differs.

```python run type
gpus = {  # Runpod: dollars an hour; maker: GB, GB/s
    "L4": (0.69, 24, 300), "RTX 4090": (0.89, 24, 1008),
    "L40S": (1.09, 48, 864), "RTX 5090": (1.39, 32, 1792),
    "A100 SXM": (2.19, 80, 2039), "H100 SXM": (4.39, 80, 3350),
    "H200 SXM": (5.29, 141, 4800), "B200": (8.99, 180, 7700)}

rows = [(3600 * speed / price / 1000, price / gb * 100, n)
        for n, (price, gb, speed) in gpus.items()]
for traffic, per_gb, name in sorted(rows, reverse=True):
    print(f"{name:9} {traffic:5.0f} TB read per dollar, "
          f"{per_gb:3.1f} cents an hour per GB")
```

The L4 has the lowest price for an hour, and gives the least memory traffic for a dollar. The two desktop cards give the most, but a model of 40 GB does not fit in them. The data centre chips cost more for each byte. You pay that for models that fit nowhere else, for fast calculation, and for fast links.

So choose in this order: first what [fits](@will-it-fit), then the price for a token (the sum is in [What a million tokens cost you](@gpu-bill)), then the price for an hour.

::: note Prices of the other kinds of provider
**Seconds of an H100, given as one hour:** Beam $3.50, Modal $4.29, Replicate $5.49, Runpod Serverless $5.89, Baseten $6.50. Beam and Modal add processor and memory.

**A million tokens of the same model, GLM-5.3, input and output:** DeepInfra $0.56 and $2.50, Together $1.26 and $3.96, Fireworks $1.40 and $4.40. A low price can mean a model with fewer bits, or a slower one. The pages do not say, so run your [own test](@own-test).

All of them, with links, are in the [provider table](@provider-table).
:::

::: exercise Is spot worth it?
A training run needs 100 hours on an H100. At Together, on demand costs $3.99 and preemptible $2.00. Suppose they take the machine away 10 times, and each time you lose half an hour of work and wait half an hour for a new one. What does the run cost, and how long does it take?
---
```python run
hours, stops = 100, 10
paid = hours + stops * 0.5                 # lost work is paid again
print(f"on demand ${hours * 3.99:.0f}, {hours} hours")
print(f"spot      ${paid * 2.00:.0f}, {paid + stops * 0.5:.0f} hours")
```
Spot costs about half, and the run ends 10 hours later. This works only if you save a [checkpoint](@rent-first-gpu) often. Without one, a single stop at hour 99 costs you everything.
:::

::: quiz You need a GPU for one long training run that can stop and go on at any time. You are in no hurry. Which plan?
- [x] Spot
- [ ] Reserved for one year
- [ ] On demand
---
Work that can be interrupted is what spot is made for. A year is far too long a promise for one run.
:::

::: recap
- The same SXM chip costs three times as much at one company as at another. Compare PCIe with PCIe and SXM with SXM.
- Spot often costs about half or less, if your work survives a stop.
- A discount plan does not promise a machine. A capacity block does.
- Compare the price for each token, not the price for each hour.
:::
