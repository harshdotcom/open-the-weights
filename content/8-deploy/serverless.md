---
title: Pay nothing while nobody asks
lead: "Serverless GPUs switch off between questions. You compute how long the first user waits when one wakes up, and from how many busy hours a normal rental is cheaper."
docs: Modal, cold starts | https://modal.com/docs/guide/cold-start.md; Runpod, serverless pricing | https://docs.runpod.io/serverless/pricing.md; Runpod, price list | https://www.runpod.io/pricing
---
::: strip
```fig h=240 alt="A day of 24 hours. The rented GPU is billed all day, 21.36 dollars. The serverless one is billed only for six busy hours, 8.04 dollars."
t(180, 26, 'one day, six busy hours', {b:true});
t(20, 62, 'rented', {a:'start', size:14}); t(340, 62, '$21.36', {a:'end', size:14, mono:true, c:'neg'}); stack(20, 70, 320, 34, [['', 24, 'neg']]);
t(20, 136, 'serverless', {a:'start', size:14}); t(340, 136, '$8.04', {a:'end', size:14, mono:true, c:'pos'}); line(20, 178, 340, 178, {c:'line'}); const X = h => 20 + h * 320 / 24;
[[9, 12], [14, 17]].forEach(([a, b]) => stack(X(a), 144, X(b) - X(a), 34, [['', 1, 'pos']])); [0, 6, 12, 18, 24].forEach(h => t(Math.min(332, Math.max(28, X(h))), 200, h + 'h', {size:13, c:'soft', mono:true}));
```
The same card, an RTX 4090 at Runpod. An hour of serverless costs more, but there are fewer of them.

```fig h=240 alt="A cold question waits for boot, loading and preparing before the answer. A warm question is answered at once."
t(180, 26, 'the price: a cold start', {b:true});
time(10, 50, 340, [['cold', [[0, 2, 'sand'], [2, 18, 'neg', 'load'], [18, 42, 'soft', 'prepare'], [42, 46, 'pos']]], ['warm', [[0, 4, 'pos']]]], {lw:54, rh:50, end:48});
t(180, 206, 'only the last piece is the answer', {size:14, c:'pos'});
```
Whoever comes first after a quiet time waits for the whole start.
:::

## What the word means

There is a server, of course. **Serverless** means that you do not keep one. You give the provider a container and a function. When a question comes, a copy wakes up. When it has been quiet for a while, the copy is stopped, and the bill stops too. This is called **scaling to zero**.

Three times matter:

- **Cold start:** from the first question to a ready model.
- **Work:** the seconds in which it answers.
- **Idle window:** how long a copy stays awake after the last answer, in case someone else comes. You pay for it. Modal keeps a copy for 60 seconds unless you change it, Runpod for 5 seconds (read on 31 December 2026, Runpod's page in a copy of October).

## How long is a cold start?

Modal writes that a container boots in about one second. Then **your** part begins: gigabytes must go from a disk to the GPU, and the engine must get ready.

```python run type
boot = 1.0                              # s, Modal's figure
speed = 1.0                             # GB per second, an example
models = {"0.8B, 16 bits": (1.8, 10), "8B, 8 bits": (8.2, 25),
          "8B, 16 bits": (16.4, 25), "70B, 4 bits": (35.0, 40)}

for name, (gb, prepare) in models.items():     # prepare: a guess, in s
    total = boot + gb / speed + prepare
    print(f"{name:14} {boot:.0f} + {gb / speed:4.1f} + {prepare} "
          f"= {total:3.0f} s")
```

Measure your own numbers, since the disk and the engine differ from place to place. Three things make it shorter: fewer bits, weights on a fast disk near the GPU, and the saved compile cache from [the container lesson](@container).

## When is it cheaper?

The serverless price for each hour is higher. An RTX 4090 costs $0.89 an hour as a normal machine at Runpod, and $1.34 as serverless. So the line is easy to find: 0.89 / 1.34 = 66%. If the copy is awake more than about 16 hours a day, rent the machine.

But "awake" is more than "working". Let a day of random questions run through a simulation. Each answer takes 3 seconds of work, and a cold start 20.

```python run
import random

def day(questions, work=3, cold=20, window=60, seed=1):
    r = random.Random(seed)
    times = sorted(r.uniform(0, 86400) for _ in range(questions))
    free, awake, colds = -1e9, 0, 0        # free: when the copy gets idle
    for t in times:
        if t > free + window:              # it sleeps: wake it up
            awake += window if colds else 0
            colds += 1
            start = t + cold
            awake += cold + work
        else:
            start = max(t, free)
            awake += start - free + work
        free = start + work
    return awake + window, colds

for n in (50, 500, 2000, 10000):
    s, colds = day(n)
    print(f"{n:6} questions: awake {s / 3600:4.1f} h, ${s / 3600 * 1.34:5.2f}, "
          f"cold for {colds / n:4.0%}   (rented: $21.36)")
```

With 50 questions a day it costs less than a tenth of the rent, but nearly everyone waits 20 seconds. With 2,000, the copy is awake for 19 hours, and the rented machine is cheaper **and** always warm. Serverless is for traffic with real pauses: a tool for office hours, a demo, a job each night.

::: predict The same 500 questions, but the copy sleeps after 5 seconds instead of 60. Is that better?
```python run
import random

def day(times, window, work=3, cold=20):
    free, awake, colds = -1e9, 0, 0
    for t in times:
        if t > free + window:
            awake += (window if colds else 0) + cold + work
            colds += 1
            free = t + cold + work
        else:
            start = max(t, free)
            awake += start - free + work
            free = start + work
    return awake + window, colds

r = random.Random(1)
times = sorted(r.uniform(0, 86400) for _ in range(500))
for window in (5, 60, 300):
    s, colds = day(times, window)
    print(f"window {window:3} s: ${s / 3600 * 1.34:5.2f} a day, "
          f"cold for {colds / 500:.0%} of the questions")
```
---
Cheaper, and worse for the users: nine of ten questions are cold ones. A long window makes most answers quick and costs more, here even more than the rented machine. The window is the switch between money and waiting, and no setting gives you both.
:::

::: trap One user, one minute, three bills
The bill of a cold start is not only GPU seconds. Some providers count the processor and the memory extra (Modal, Beam and Cloud Run do), and some charge for loading as well. Hugging Face Endpoints answer with error 503 while a sleeping model wakes, so your app must wait and ask again. Read the rules of your provider before you compare prices.
:::

::: exercise A school
120 pupils use a tutor from 9 to 13 and from 14 to 16 o'clock, on 22 days a month. In these hours the copy never sleeps. Compare a month of serverless RTX 4090 with a rented one that runs all the time, and with one that you switch on and off by a timer.
---
```python run
hours = (4 + 2) * 22
print(f"serverless:  {hours} h x $1.34 = ${hours * 1.34:.2f}")
print(f"always on:   {24 * 30} h x $0.89 = ${24 * 30 * 0.89:.2f}")
print(f"with a timer: {hours} h x $0.89 = ${hours * 0.89:.2f}, plus the disk")
```
When you know the hours, a timer beats serverless. What it cannot do is wake up for the one pupil who learns on Sunday. A stopped machine often still pays for its disk.
:::

::: quiz Your page gets about one question every ten minutes, day and night, and each user leaves after 5 seconds of waiting. What fits?
- [ ] Serverless with a window of 60 seconds
- [x] An API of an open model, or a small GPU that is always on
- [ ] Serverless with a window of 5 seconds
---
With a question every ten minutes, almost every one is a cold start, far above 5 seconds. An [API](@api-rent-own) is always warm, because other customers keep it busy.
:::

::: recap
- Serverless means: a copy wakes up for a question and sleeps after a quiet time.
- Cold start = boot + weights / speed + preparing the engine.
- It is cheaper below a certain share of awake hours, here 66%.
- The idle window trades money for waiting. Traffic without pauses belongs on a rented GPU or an API.
:::
