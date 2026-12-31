---
title: Seven kinds of GPU provider
lead: "Some sell you a whole machine, some sell seconds, some sell only the answer. Choose the kind first. The company and the price come after."
docs: Runpod prices | https://www.runpod.io/pricing; Modal, cold start | https://modal.com/docs/guide/cold-start.md; Colab, questions and answers | https://research.google.com/colaboratory/faq.html
---
::: strip
```fig w=720 h=310 alt="Who does the work: with a rented machine you do most of it, with a model API almost nothing." cap="Who does which work. The more they do, the less you can change."
const cols = ['own computer', 'rented machine', 'serverless GPU', 'model API'], rows = ['chip and power', 'driver and system', 'start, stop, scale', 'server program', 'model file', 'your app and data'];
const you = [6, 5, 3, 1];
cols.forEach((c, i) => { const x = 170 + i * 136; t(x + 62, 26, c, {b:true, size:15}); rows.forEach((r, j) => { const mine = 6 - j <= you[i]; box(x, 40 + j * 38, 124, 33, mine ? 'you' : 'they', {fill: mine ? 'pos' : 'n', size:14}); }); });
rows.forEach((r, j) => t(158, 62 + j * 38, r, {a:'end', size:14}));
t(170, 292, 'more work, more freedom', {a:'start', size:13, c:'soft'}); t(702, 292, 'less work, less freedom', {a:'end', size:13, c:'soft'});
```
On your own computer everything is your job. At a model API only your program and your data are left, and the model is one that they chose.
:::

## What are you really buying?

"I need a GPU" can mean four different things. You want a **machine** for some hours or months. You want **seconds** of a GPU when somebody asks something. You want a **result**, such as tokens or a finished training job. Or you want to **learn** and pay nothing.

There are seven kinds of provider for these four needs.

| Kind | Examples | You pay for | Good for | Take care |
|---|---|---|---|---|
| 1. Big cloud | AWS, Google Cloud, Azure, Oracle | Hours of a machine, plus disk, network, IP address | Companies with strict rules, or whose data is already there | High price for an hour, many extra lines on the bill |
| 2. GPU cloud | Lambda, CoreWeave, Nebius, Crusoe, E2E Networks | Minutes or hours of a machine built for GPUs | Training for days, steady serving | Some sell only whole servers with 8 GPUs |
| 3. Marketplace | Vast.ai, Runpod, Prime Intellect | Seconds of a machine that often belongs to someone else | Cheap tests with public data | You may not know the owner. No private data |
| 4. Serverless GPU | Modal, Runpod Serverless, Replicate, Baseten, Beam, Cloud Run | Seconds while your program is awake | Apps with quiet hours, demos | The first person waits while the model loads |
| 5. Model API | Together, Fireworks, Groq, DeepInfra, OpenRouter | A million tokens | The first version of nearly every app | You use the models that they offer |
| 6. Managed fine-tuning | Together, Tinker, Fireworks, AWS Bedrock | A million tokens of training | [LoRA](@lora-idea) without a server | A minimum price for each job; can you download the result? |
| 7. Free notebook | Google Colab, Kaggle, Modal's free credit | Nothing | Learning, small models | Time limits, and no promise that a GPU is free |

What suits whom is our advice. The facts behind it were read on the providers' own pages on 31 December 2026. All prices are in the next lesson, [One GPU, many prices](@provider-prices), and in the [provider table](@provider-table).

A few names are in two rows. Runpod sells whole machines and serverless seconds. It takes no new outside owners any more, so new machines there are its own. Together sells tokens, training jobs and clusters. So ask for the **kind**, not only for the name.

## A machine or seconds?

The choice between kinds 1 to 3 and kind 4 is a sum. A machine costs money for all 24 hours. A serverless GPU costs more for an hour, but only for the hours in which it is awake. Take one provider, Runpod, with both prices for the same cards (price pages read on 31 December 2026).

```python run
cards = {"L4": (0.69, 0.75), "H100 SXM": (4.39, 5.89)}
for card, (machine, seconds) in cards.items():
    print(f"{card}: machine ${machine * 24 * 30:,.0f} a month")
    for hours in (1, 8, 24):
        print(f"   awake {hours:2} h a day: ${seconds * hours * 30:7,.0f}")
    print(f"   the same price at {24 * machine / seconds:.1f} h a day")
```

If nobody uses your app at night, seconds win. If it is busy nearly all day, the machine wins. Two things make "awake" longer than you think: loading the model, and the waiting time after the last question. Modal, for example, keeps a program awake for 60 seconds after the last call unless you change it, and you pay for that ([its guide](https://modal.com/docs/guide/cold-start.md)). You do this sum in full in [Pay only while it answers](@serverless).

## Start at the easy end

::: steps From an idea to your own GPUs
```fig h=200 alt="Step one: a free notebook to learn and try."
t(180, 28, '1. learn', {b:true}); minnow(140, 78, 1.3); t(180, 160, 'free notebook, small model', {size:14}); t(180, 184, 'Colab, Kaggle', {size:13, c:'soft'});
```
Try a small model with your own questions. This costs nothing but time.

```fig h=200 alt="Step two: a model API, paid by the token."
t(180, 28, '2. first users', {b:true}); tokens(82, 74, ['One', ' day', ' the', ' cat'], {size:16}); t(180, 160, 'model API, paid by the token', {size:14}); t(180, 184, 'no server to look after', {size:13, c:'soft'});
```
Build the app on an API. If nobody comes, you have lost almost nothing.

```fig h=200 alt="Step three: serverless GPU for your own tuned model, awake only when asked."
t(180, 28, '3. your own model', {b:true}); [[40, 22], [92, 40], [170, 14], [214, 52], [300, 20]].forEach(([x, w]) => box(x, 70, w, 40, '', {fill:'pos', r:4})); line(30, 112, 330, 112); t(180, 160, 'serverless GPU, paid by the second', {size:14}); t(180, 184, 'asleep between the questions', {size:13, c:'soft'});
```
Your fine-tuned model runs only while somebody asks.

```fig h=200 alt="Step four: a rented GPU machine that is busy all day."
t(180, 28, '4. busy all day', {b:true}); box(30, 70, 300, 40, 'at work', {fill:'pos', r:4}); line(30, 112, 330, 112); t(180, 160, 'rented machine, paid by the hour', {size:14}); t(180, 184, 'cheapest once it is full', {size:13, c:'soft'});
```
When the GPU has work most of the day, a machine is the cheapest way. Then you also have the most work with it.
:::

This order is a rule of thumb. Two reasons to jump ahead: your data may not leave your own machines, or no API offers the model you need.

::: trap Private data on a stranger's machine
On a marketplace the computer can belong to anybody. Whoever owns the machine can, in principle, read its memory and its disk. Vast.ai offers a "Secure Cloud" filter that shows only data centres with an ISO 27001 certificate, a check of how a company handles security. Use such a filter, and send only data that could be public.
:::

::: exercise Choose the kind
Which kind fits? (a) Meera wants to learn LoRA this weekend. (b) Ravi's shop has a helper that gets 300 questions a day. (c) A hospital wants to summarise its letters, and the letters must stay in its own cloud account. (d) Zoya trains a 9B model for three days without a break.
---
(a) A free notebook, or a managed service with a small minimum price. (b) A model API: 300 questions a day are far too few to fill a GPU. (c) A big cloud, or a GPU cloud with the right contract and certificates, in the right country. (d) A machine from a GPU cloud, with a checkpoint every hour or so.
:::

::: quiz Your tuned model is used by 40 people, only in office hours, with long quiet times between. What is the best first choice?
- [ ] A reserved H100 for one year
- [x] A serverless GPU that goes to sleep between the questions
- [ ] A free notebook that stays open
---
You pay for the awake seconds only. A reserved GPU would sleep all night at full price, and free notebooks end their sessions by themselves.
:::

::: recap
- Decide what you buy: a machine, seconds, a result, or a place to learn.
- The more the provider does, the less you can change.
- Machines win when they are busy most of the day. Seconds win when they are not.
- Never put private data on a machine whose owner you do not know.
:::
