---
title: What "fast" means
lead: "Four measurements tell you whether people will call your model fast. You will calculate each of them from a list of times."
docs: vLLM benchmark command | https://raw.githubusercontent.com/vllm-project/vllm/v0.36.0/docs/benchmarking/cli.md
---
::: strip
```fig w=720 h=200 alt="One request on a time line: sent at zero, waits in a queue, first token after 0.6 seconds, then thirteen more tokens at equal distances until the end."
const X = s => 40 + s * 380; line(40, 90, 700, 90, {c:'soft'});
box(X(0), 66, X(.25) - X(0), 48, 'wait', {fill:'line', tc:'ink'}); box(X(.25) + 2, 66, X(.6) - X(.25) - 2, 48, 'read the prompt', {fill:'pos', size:14});
for (let i = 0; i < 14; i++) line(X(.6) + 8 + i * 27, 70, X(.6) + 8 + i * 27, 110, {c:'neg', sw:5});
t(X(0), 48, 'sent', {a:'start', c:'sand'}); t(X(.6) + 6, 48, 'first token', {c:'hot'}); t(X(.6) + 8 + 13 * 27, 48, 'last token', {c:'sand'});
under(X(0), 122, X(.6) + 4, 'time to first token', {c:'hot'}); under(X(.6) + 116, 122, X(.6) + 143, 'time between tokens', {c:'neg'});
t(40, 184, 'whole answer = time to first token + (number of tokens - 1) x time between tokens', {a:'start', c:'soft', size:14});
```
One request, seen by the person who sent it. Two gaps matter: the one before the first token, and the small ones after it.
:::

## Two waits, not one

A single number like "2.4 seconds" hides what a person feels. Split it.

- **Time to first token** (TTFT): from sending the question to seeing the first piece. It holds the queue and [the reading](@two-phases). A chat with a long wait here feels broken.
- **Time between tokens** (TPOT or ITL, "time per output token", "inter-token latency"): the rhythm of the stream. It is set by [memory speed](@speed-limit).

People read at roughly 3 to 5 words a second, as a rule of thumb. Time yourself on this page. An English word is a little more than one token, so a stream of 10 tokens a second already keeps ahead of most readers. Faster than that helps when nobody reads along: programs, agents, long code.

```python run
def answer_time(first, gap, tokens):
    return first + gap * (tokens - 1)

for name, first, gap in [("A, quick to begin", 0.3, 0.050),
                         ("B, quick to write", 1.5, 0.010)]:
    for tokens in (20, 400):
        print(f"{name}: {tokens:3} tokens in "
              f"{answer_time(first, gap, tokens):5.2f} s")
```

For a short reply A wins, for a long one B. Which system is faster depends on the job. So write down your own typical lengths before you compare.

## The unlucky ones

With many users, each request has its own time. The average is a bad summary, because a few very slow answers hide in it. Sort the times and read off positions instead. The **median** (p50) is the time that half of the people stay under. **p99** is the time that 99 of 100 stay under.

```python run
import random, statistics

r = random.Random(4)
times = [r.uniform(0.2, 0.5) for _ in range(970)]
times += [r.uniform(4, 9) for _ in range(30)]     # these met a full server
times.sort()
print(f"average {statistics.mean(times):.2f} s")
for p in (50, 95, 99):
    print(f"p{p} {times[int(len(times) * p / 100) - 1]:.2f} s")
```

```fig w=720 h=190 alt="A thousand requests as dots on a time line: nearly all between 0.2 and 0.5 seconds, thirty between 4 and 9 seconds." cap="The same thousand requests (on the left, one dot stands for four people). The average stands where almost nobody is."
const X = s => 40 + s * 70, rr = (i, k) => (Math.sin(i * k) * 43758.5453) % 1; line(40, 130, 690, 130, {c:'soft'});
for (let i = 0; i < 240; i++) dot(X(.2 + .3 * Math.abs(rr(i, 12.9))), 62 + 60 * Math.abs(rr(i, 78.2)), 1.8, 'neg');
for (let i = 0; i < 30; i++) dot(X(4 + 5 * Math.abs(rr(i, 9.7))), 70 + 50 * Math.abs(rr(i, 31.4)), 3.2, 'pos');
[0, 2, 4, 6, 8].forEach(s => t(X(s), 150, s + ' s', {size:13, c:'soft', mono:true})); t(X(.35), 46, '970 people', {c:'neg'}); t(X(6.5), 46, '30 people', {c:'pos'});
line(X(.54), 56, X(.54), 130, {c:'hot', dash:true}); t(X(.54) + 8, 100, 'average', {a:'start', c:'hot'}); t(360, 178, 'time to first token', {c:'soft', size:13.5});
```

The average looks fine and the median looks excellent. Only p99 shows that three people in a hundred waited for many seconds. Someone who asks 30 questions a day meets such a wait on most days.

::: predict A person asks 30 questions a day. Each has a 3% chance of a slow answer. How likely is at least one slow answer today?
```python run
print(f"{1 - 0.97 ** 30:.0%}")
```
---
60%. A rare problem per request is a common problem per person. This is why teams that run servers promise a p95 or p99, not an average.
:::

## The number for the owner

**Throughput** counts all tokens for all people, per second. The user does not feel it, but it decides [what a token costs](@gpu-bill). It often pulls against the other numbers: when you put more people into one pass, throughput goes up and each person's stream gets a bit slower.

::: idea Write the target first
A useful target names three things: a percentile, a time and a load. For example "p95 time to first token under 1 second with 50 people at once". Then "fast enough" has an answer.
:::

::: trap "This provider is faster: 5,000 tokens a second!"
Ask: for one person, or for all together? With 200 people, 5,000 a second is 25 for each. Both numbers are honest, but only one describes your screen.
:::

::: exercise Read a report
A test with 40 people at once says: 2,000 tokens a second in total, p99 time to first token 3.8 s, median 0.4 s. What does one person's stream look like, and what would you repair first?
---
2,000 / 40 = 50 tokens a second each, more than anyone reads. The stream is fine. The first token is not: a median of 0.4 s and a p99 of 3.8 s means that some people wait in the queue, or behind someone's very long prompt. Look at the queue before you buy a faster GPU. [Load test](@load-test) shows how to find the point where this begins.
:::

::: quiz You shorten a system prompt from 6,000 to 1,000 tokens. Which measurement improves most?
- [ ] The time between tokens
- [x] The time to first token
- [ ] The number of tokens in the answer
---
A shorter prompt means less to read, and reading comes before the first token. The gaps between tokens change only a little, through the smaller cache.
:::

::: recap
- Time to first token: queue plus reading. Time between tokens: the writing.
- p50 is the usual case, p95 and p99 are the unlucky people. The average hides them.
- Throughput is the sum over everyone, and it sets the price.
:::
