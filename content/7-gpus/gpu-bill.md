---
title: What a million tokens cost you
lead: "You rent hours, but you use tokens. One division joins the two, and it shows why an idle GPU is the most expensive one."
docs: Runpod prices | https://www.runpod.io/pricing; Together prices | https://www.together.ai/pricing; Modal prices | https://modal.com/pricing
---
::: strip
```fig h=260 alt="Dollars for a million tokens: 30.49 with 1 person in the batch, 3.81 with 8, 0.61 with 64."
t(180, 26, 'one hour of an H100: $4.39', {b:true});
bars(4, 50, [['1 person\n', 30.49, 'pos'], ['8 people\n', 3.81, 'pos'], ['64 people\n', .61, 'hot']], {w:170, lw:88, rh:46, fmt: v => '$' + v.toFixed(2)});
t(180, 212, 'for a million written tokens', {size:14, c:'soft'}); t(180, 238, 'at 40, 320 and 2,000 tokens a second', {size:14, c:'soft'});
```
The hour costs the same three times. What changes is how many people share it. The speeds are examples.

```fig h=260 alt="Cost of a million tokens falls steeply as the GPU is busy for more of the day."
const p = []; for (let x = 5; x <= 100; x += 2.5) p.push([x, .61 / x * 100]);
const q = plot(52, 44, 280, 150, [{p, c:'pos'}], {x0:0, x1:100, y0:0, y1:13, xt:[[10,'10'], [50,'50'], [100,'100']], yt:[[0,'0'], [6,'6'], [12,'12']], xl:'percent of the day that it is busy', yl:'dollars a million'});
[[10, '$6.10', 26, -2], [50, '$1.22', 6, -12], [100, '$0.61', -16, -14]].forEach(([x, s, dx, dy]) => { const a = q.at(x, 61 / x); dot(a[0], a[1], 5, 'hot'); t(a[0] + dx, a[1] + dy, s, {size:14, c:'hot'}); });
```
The same GPU with 64 people at a time. If it works only a tenth of the day, each token costs ten times as much.
:::

## One division

You pay for an hour. In this hour the GPU writes some number of tokens. So:

**price of a million tokens = price of an hour / tokens in an hour x 1,000,000**

```python run type
def per_million(dollars_an_hour, tokens_a_second, busy=1.0):
    tokens_an_hour = tokens_a_second * 3600 * busy
    return dollars_an_hour / tokens_an_hour * 1e6

for speed in (40, 320, 2000):
    for busy in (1.0, 0.3):
        cost = per_million(4.39, speed, busy)
        print(f"{speed:5} tokens/s, busy {busy:4.0%} of the time: ${cost:6.2f}")
```

The price of the hour is Runpod's for an H100 SXM, read on 31 December 2026. The speeds are examples. Yours come from a [load test](@load-test) with your own model and your own kind of questions.

Three things make tokens cheap: a low price for the hour, high speed for all people together, and few idle hours. Most people look only at the first. The other two often matter more, as the numbers show: from $101.62 down to $0.61 for the same hour.

::: widget gpu-bill
Put in a price from [One GPU, many prices](@provider-prices). Then change only the part of the day that is busy, and watch the last line.
:::

## Everything else on the bill

The hour of the GPU is not the whole bill. These are real examples, with the pages where we read them.

| Line | Example | What to do |
|---|---|---|
| Idle hours | An H100 at $4.39, left on for a weekend of 48 hours: $210.72 | Stop by itself, or [sleep](@serverless) |
| Disk | Runpod: $0.10 for a GB each month, $0.20 when the machine is [stopped](https://docs.runpod.io/pods/pricing.md) (copy of October 2026) | Delete, do not only stop |
| Data going out | [Google](https://cloud.google.com/vpc/network-pricing?hl=en): $0.12 for a GiB to North America (copy of October 2026). Free at Lambda, CoreWeave, Crusoe and Runpod | Keep data and GPU in one place |
| Data coming in | [Vast.ai](https://docs.vast.ai/guides/reference/billing.md) charges both ways, so the model download costs too | Compare this price as well |
| Public IP address | [AWS](https://aws.amazon.com/en/vpc/pricing/): $0.005 an hour, about $3.65 a month | Give back the ones you do not use |
| Processor and memory | [Modal](https://modal.com/pricing), Beam and Cloud Run add them to the GPU | Add them up before you compare |
| Waiting after the last question | Modal: 60 seconds each time, unless you change it | Shorten it |
| A minimum | [Together](https://www.together.ai/pricing): a small tuning job of $0.34 costs $4 | Collect small tests into one |
| Tax | E2E Networks adds 18% GST | Put it into the plan |

Add them up for one month. The example is a small service on one L4 that runs all the time.

```python run
hours = 730
lines = {
    "GPU, L4 at $0.69 an hour": 0.69 * hours,
    "disk, 200 GB at $0.10": 200 * 0.10,
    "IP address, $0.005 an hour": 0.005 * hours}
total = sum(lines.values())
for name, cost in lines.items():
    print(f"{name:28} ${cost:7.2f}")
print(f"{'together':28} ${total:7.2f}")

answers = 3000 * 30                       # 3,000 answers a day
print(f"for one answer: {total / answers * 100:.2f} cents")
```

The prices are from different companies, so take this as a form to fill in. The last line is the number to show to someone who decides. "Six tenths of a cent for each answer" says more than "$527 a month".

## Reading costs too

When people send long texts, most of the work is reading, not writing. A GPU reads many more tokens in a second than it writes, because [all the tokens of a prompt are read together](@two-phases). This is why APIs have two prices. Together asks $0.17 for a million tokens that Qwen3.5 9B reads and $0.25 for a million that it writes.

So count both for your own GPU, or measure whole answers: how many complete answers, with your usual question length, does it give in an hour?

::: trap Comparing your best case with their normal case
"My GPU makes a million tokens for $0.61, and the API wants $1." The first number holds only if the GPU is full, day and night. At 30% busy it is $2.03. Compare the bill for a whole month with the bill for the same tokens at the API. That comparison is the first lesson of [part 8](@api-rent-own).
:::

::: hand A 70B model for one person
A 70B model in 4 bits needs to read 35 GB for each token. An H100 SXM reads 3,350 GB a second and costs $4.39 an hour. What is the lowest possible price of a million tokens if one person uses it alone?
---
Speed limit: 3,350 / 35 = about 96 tokens a second. In an hour: 96 x 3,600 = 345,600 tokens. Price: 4.39 / 345,600 x 1,000,000 = **$12.70** for a million. Real speed is lower, so the real price is higher. One person alone on a large GPU is a luxury. With 30 people in the batch the same hour gives many times the tokens.
:::

::: exercise Which one is cheaper?
GPU A costs $0.69 an hour and writes 400 tokens a second with a full batch. GPU B costs $4.39 and writes 4,000. You need 20 million tokens a day. Work out the price of a million tokens for a full GPU, then the bill of a day for each.
---
```python run
from math import ceil

need = 20e6
for name, price, speed in [("A", 0.69, 400), ("B", 4.39, 4000)]:
    per_day = speed * 86400
    n = ceil(need / per_day)
    print(f"{name}: ${price / (speed * 3600) * 1e6:.2f} a million when full, "
          f"{n} GPU, ${n * price * 24:.2f} a day, busy {need / per_day / n:.0%}")
```
B makes the cheaper token when it is full. But this job does not fill it: B stands still nearly all day. For 20 million tokens a day, A is far cheaper. The better GPU is the one that you can fill.
:::

::: quiz Your GPU is busy 20% of the day. Which change lowers the price of a token most?
- [ ] A provider that is 10% cheaper
- [x] Bringing more work to it, until it is busy 60% of the day
- [ ] A faster disk
---
Three times the work for the same bill means a third of the price for each token. If there is no more work, let it sleep, or use a smaller GPU.
:::

::: recap
- Price of a million tokens = price of an hour divided by the tokens of an hour, times a million.
- Many people in the batch and few idle hours matter more than a cheap hour.
- Add disk, traffic, IP address, waiting time and tax.
- The number to report is the cost of one useful answer.
:::
