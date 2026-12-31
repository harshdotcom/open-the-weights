---
title: Pay per token, rent, or buy
lead: "There are three ways to run a model for real people. After this lesson you can say which one is cheaper for your own numbers, and when the cheaper one is the wrong one."
docs: Together AI, price list | https://www.together.ai/pricing; Runpod, price list | https://www.runpod.io/pricing
---
::: strip
```fig h=246 alt="The cost of an API rises with every token. A rented GPU costs the same all day. The lines cross at 138 million tokens a day."
const p = plot(48, 34, 290, 160, [{p:[[0,0],[220,41.8]], c:'pos'}, {p:[[0,26.16],[220,26.16]], c:'neg'}], {xt:[[0,'0'],[100,'100'],[200,'200']], yt:[[0,'$0'],[20,'$20'],[40,'$40']], x0:0, x1:220, y0:0, y1:44, xl:'million tokens a day', yl:'cost of one day'});
const q = p.at(137.7, 26.16); ring(q[0], q[1], 9, {c:'hot', sw:2.5}); t(q[0] + 28, q[1] + 48, '138 million', {c:'hot', b:true, size:14});
t(152, 166, 'API', {c:'pos', size:15}); t(108, 86, 'rented GPU', {c:'neg', size:15});
```
A 9B model by the token, or one rented L40S for the whole day. Below 138 million tokens a day, the API costs less.

```fig h=246 alt="A bought computer starts at 5,000 dollars. A GPU rented day and night passes it after 158 days, one rented two hours a day hardly rises."
const p = plot(56, 34, 282, 160, [{p:[[0,0],[200,6672]], c:'pos'}, {p:[[0,5000],[200,5336]], c:'neg'}, {p:[[0,0],[200,556]], c:'pos', dash:true}], {xt:[[0,'0'],[100,'100'],[200,'200']], yt:[[0,'$0'],[2500,'$2,500'],[5000,'$5,000']], x0:0, x1:200, y0:0, y1:6900, xl:'days', yl:''});
const q = p.at(157.8, 5265); ring(q[0], q[1], 9, {c:'hot', sw:2.5}); t(q[0] + 14, q[1] + 32, 'day 158', {c:'hot', b:true, size:14});
t(130, 66, 'bought', {c:'neg'}); t(64, 100, 'rented day and night', {c:'pos', size:13.5, a:'start'}); t(262, 162, 'rented, 2 hours a day', {c:'pos', size:13.5});
```
Buying wins only when the machine works. At two hours a day, renting needs more than five years to cost as much.
:::

## Three ways, three meters

**An API** sells tokens. Someone else owns the GPUs, runs the server and shares it between many customers. You pay for what you use, and nothing at night.

**A rented GPU** sells hours. You run the server. The meter runs while the machine is on, whether anyone asks a question or not.

**Your own machine** is paid once, then costs electricity, space and your weekends.

So the question is never "which is cheap?" but "how many tokens a day do I have, and how evenly do they come?"

## The first break-even

Take one model, `Qwen3.5-9B`. Together sells it at $0.17 for a million input tokens and $0.25 for a million output tokens. An L40S with 48 GB, large enough for this model, costs $1.09 an hour at Runpod. Both prices were read on 31 December 2026.

Most applications read more than they write. Here three tokens are read for each one written.

```python run type
read, write = 0.17, 0.25          # dollars per million tokens
hour = 1.09                       # dollars per GPU-hour

mixed = (3 * read + 1 * write) / 4
day = hour * 24
cross = day / mixed               # million tokens
print(f"API: ${mixed:.2f} per million tokens, mixed")
print(f"GPU: ${day:.2f} a day")
print(f"equal at {cross:.0f} million tokens a day")
print(f"that is {cross * 1e6 / 86400:,.0f} tokens every second, all day")
```

The last line is the honest one. To win, the GPU must handle that many tokens **every second for 24 hours**, and your users sleep. If they come during 8 hours only, it must be three times as fast in those hours.

Whether your GPU reaches that speed is not in any price list. You find it by [measuring](@load-test).

::: widget api-or-own
Start with 0.19 for the API and 1.09 for the GPU. Then put in a larger model. gpt-oss-120b costs $0.10 for input and $0.50 for output at Baseten, so $0.20 mixed in the same way. It needs a GPU with 80 GB, for example an H100 for $4.50 an hour at Nebius (both read on 31 December 2026). The API price hardly moves, the crossing point moves far to the right.
:::

## The second break-even

Now rent against buy. The numbers here are an example, so put in your own: a computer with one strong GPU for $5,000, using 0.7 kilowatt, electricity at $0.10 for a kilowatt-hour. The rent is $1.39 an hour, which is what Runpod asks for an RTX 5090.

```python run
price, kw, power, rent = 5000, 0.7, 0.10, 1.39

for hours in (24, 8, 2):
    saved = hours * (rent - kw * power)      # each day
    days = price / saved
    print(f"{hours:2} hours a day: ${saved:5.2f} saved, "
          f"paid back in {days:5.0f} days ({days / 365:.1f} years)")
```

Hardware also gets old. A GPU that needs five years to pay for itself will be a slow one by then.

::: idea Count busy hours, not hours
An API is paid by work, a GPU by time. A GPU becomes cheap only when it is busy.
:::

## When cost is not the reason

People also leave the API for reasons that no sum shows:

- **The weights are yours.** You [tuned the model](@need-tuning), and the API does not offer it, or asks a high price to host it.
- **The data must stay.** A contract, a law or a hospital says that no text leaves the building.
- **The model must not change.** An API can retire a model. A file on your disk stays the same file.
- **There is no network**, on a ship, in a field, in a factory.

And one reason to stay: with an API, nobody in your team gets up at night because a server died.

::: trap Comparing your quiet GPU with their full one
"My GPU can do 5,000 tokens a second, so a million tokens cost me 6 cents." Only if there is always someone asking. At 5% use, the same million costs twenty times more. Work with the tokens you **have**, not with the tokens the GPU could do.
:::

::: exercise A small company
200 employees each send 30 requests a day. A request has 1,500 tokens in and 300 out. Compare the API and the L40S from above.
---
```python run
people, asks, tin, tout = 200, 30, 1500, 300
n = people * asks
api = (n * tin * 0.17 + n * tout * 0.25) / 1e6
print(f"{n * (tin + tout) / 1e6:.1f} million tokens a day")
print(f"API ${api:.2f} a day, GPU ${1.09 * 24:.2f} a day")
```
The API costs far less. The company would rent a GPU only for one of the reasons above. A middle way is a GPU that is [switched off when nobody asks](@serverless).
:::

::: quiz Your chatbot has 2 million tokens a day, and customer data may not leave your own cloud account. What fits?
- [ ] The API, because 2 million tokens is far below the break-even
- [x] A rented GPU in that account, although it costs more per token
- [ ] Buying a server, because 2 million tokens a day is a lot
---
The rule about the data decides first, the price second. 2 million tokens a day is small, so take the smallest GPU that holds your model.
:::

::: recap
- API: paid per token. Rented: paid per hour. Bought: paid once, plus power and care.
- Break-even in tokens a day = price of the GPU for a day / mixed price of the API for a token.
- Little traffic: API. Steady heavy traffic, your own weights or strict data: your own server.
- For a first version, an API of an open model is a good start. You can move the same model to your own GPU later.
:::
