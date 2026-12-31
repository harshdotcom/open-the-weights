---
title: Find the point where it breaks
lead: "Every server is fast with one visitor. Raise the load step by step, find the knee in the curve, and promise people a number that stays true."
docs: Benchmarking, vLLM 0.36 | https://raw.githubusercontent.com/vllm-project/vllm/v0.36.0/docs/benchmarking/cli.md
---
::: strip
```fig h=262 alt="The wait of the slowest one in a hundred is one second or less up to 4.5 questions a second, then climbs to 18 and 43 seconds."
const p = plot(48, 46, 290, 158, [{p:[[1,.08],[2,.09],[3,.11],[4,.13],[4.5,1],[5,6.66],[5.5,18.01],[6,43.38]], c:'pos', dots:true}], {x0:1, x1:6, y0:0, y1:45, xt:[[1,'1'],[2,'2'],[3,'3'],[4,'4'],[5,'5'],[6,'6']], yt:[[0,'0'],[20,'20'],[40,'40']], xl:'questions a second', yl:'seconds until the first word'});
const k = p.at(4.5, 1); ring(k[0], k[1], 12, {c:'hot', sw:2.5}); t(k[0] - 60, k[1] - 34, 'the knee', {b:true, c:'hot'}); arrow([k[0] - 44, k[1] - 27], [k[0] - 11, k[1] - 10], {c:'hot'});
```
The slowest 1 in 100 people. For a long time nothing happens. Then half a question more each second changes everything.

```fig h=262 alt="At four questions a second there are free seats; at six all seats are taken and a queue grows."
const row = (y, on, q, name) => { t(14, y - 12, name, {a:'start', size:14}); range(16, i => { const X = 14 + (i % 8) * 23, Y = y + Math.floor(i / 8) * 23; path(`M${X} ${Y}h18v18h-18z`, {fill: i < on ? 'pos' : 'card', c:'line'}); }); range(q, i => dot(212 + (i % 6) * 22, y + 10 + Math.floor(i / 6) * 23, 7, 'sand')); };
row(60, 10, 0, '4 a second: seats are free'); row(166, 16, 12, '6 a second: all taken, a queue grows');
t(274, 88, 'nobody waits', {size:14, c:'soft'}); t(180, 240, 'each second, more join than leave', {size:14, c:'hot'});
```
Before the knee a new question finds a seat. After it, the queue gets longer for as long as the crowd stays.
:::

## A server you can break for free

A model server has a fixed number of [seats](@continuous-batching). Each step writes one token for every seat, and a fuller batch takes a little longer. This small simulation has 32 seats, and people arrive at random moments.

```python run type file=server.py
import random

def serve(rate, tokens=lambda r: 200, seconds=300, seats=32):
    r, t, people = random.Random(0), 0.0, []
    while (t := t + r.expovariate(rate)) < seconds:          # random arrivals
        people.append((t, tokens(r)))
    now, seated, first = 0.0, [], []
    while people or seated:
        if not seated:
            now = max(now, people[0][0])
        new = 0
        while people and len(seated) < seats and people[0][0] <= now:
            came, left = people.pop(0)
            seated.append([came, left, True]); new += 1
        now += 0.010 + 0.0005 * len(seated) + 0.030 * new    # one step, in seconds
        for s in seated:
            if s[2]:
                first.append(now - s[0]); s[2] = False       # the first word
            s[1] -= 1
        seated = [s for s in seated if s[1] > 0]
    return sorted(first)

def at(sorted_list, share):
    return sorted_list[int(share * (len(sorted_list) - 1))]

if __name__ == "__main__":
    print("questions/s   half wait up to   1 in 100 waits longer than")
    for rate in (1, 2, 3, 4, 4.5, 5, 5.5, 6):
        w = serve(rate)
        print(f"{rate:11}   {at(w, .5):13.2f} s   {at(w, .99):24.2f} s")
```

From 1 to 4 questions a second, almost nothing changes. At 5 the middle person still waits only a moment, but the unlucky ones wait 7 seconds. At 6 everybody waits. The point where the curve turns up is the **knee**.

::: idea Promise less than the knee
Choose a limit first, for example "99 of 100 people see the first word within one second". The highest load that keeps the limit is your real capacity. Plan for about 80% of it (a rule of thumb), because real crowds come in waves.
:::

## From people to questions a second

You know your people, not your questions a second. Three numbers connect them.

```python run
people, each_day, hours, peak = 500, 40, 8, 3       # peak: 3 times the average
rate = people * each_day / (hours * 3600) * peak
answer_time = 1500 / 30                             # 1,500 tokens at 30 a second
print(f"{rate:.1f} questions a second at the peak")
print(f"{rate * answer_time:.0f} answers being written at the same moment")
```

The second line is the number of seats you need. It is always **arrivals per second times the time each one stays**, for a server as for a restaurant.

## Test the real one

vLLM brings a tool for this. Start it once for each load, and write down the P99 of the first-token time (TTFT) and of the time between tokens (ITL).

```sh plain gpu
$ vllm bench serve --backend vllm --model Qwen/Qwen3-8B \
    --endpoint /v1/completions \
    --dataset-name random --random-input-len 2000 --random-output-len 300 \
    --num-prompts 500 --request-rate 4 --seed 4
```

Raise `--request-rate` and change `--seed` each time. With the same seed the server finds the old prompts in its prefix cache and looks faster than it is. The docs warn about this. Without `--request-rate` the tool sends everything at once: that measures the highest throughput, not what people feel. For a production service the docs recommend the separate tool [GuideLLM](https://github.com/vllm-project/guidellm).

::: predict The average answer stays 200 tokens, but some answers are now very long and many are short. Same load. Who suffers?
```python run with=server.py
from server import serve, at

same = lambda r: 200
mixed = lambda r: min(2000, 1 + int(r.expovariate(1 / 200)))
for name, tokens in ("all 200 tokens", same), ("very different", mixed):
    w = serve(4.5, tokens)
    print(f"{name}: half {at(w, .5):.2f} s, 1 in 100 over {at(w, .99):.2f} s")
```
---
The middle hardly moves, and the slow end gets clearly worse. Long answers hold seats for a long time. So test with the lengths of your own service. Take real prompts from your logs if you may, without names in them.
:::

::: trap Testers that wait politely
Many tools keep a fixed number of testers, and each sends its next question only after its last answer. When the server slows down, so do the testers, and the queue never grows. Real people do not know that others are waiting. Test with a fixed rate of arrivals.
:::

::: exercise What does a promise cost?
You promise that 99 of 100 people wait less than 0.5 seconds. Find the highest rate, in steps of 0.25, that keeps the promise. How much of the rate at which everything breaks (about 5.5) is that?
---
```python run with=server.py
from server import serve, at

rate = 1.0
while at(serve(rate + 0.25), .99) < 0.5:
    rate += 0.25
print(f"{rate} questions a second, {rate / 5.5:.0%} of the breaking point")
```
The rest is not waste. It is what you pay for a short wait.
:::

::: quiz A test reports: average wait 0.4 s, P99 7 s. What is true?
- [ ] The server is fine, the average is low
- [x] The server is at its knee: a few people already wait very long
- [ ] The test is wrong, the two numbers cannot both be right
---
Averages hide the slow end. Near the knee, most people still find a seat at once, and some meet a queue.
:::

::: recap
- Waiting stays flat, then rises like a wall. Find that point before your users do.
- Seats needed = arrivals per second x time each answer takes.
- Look at P99, use real lengths, and send questions at a fixed rate.
- Change the seed, or the prefix cache flatters you.
:::
