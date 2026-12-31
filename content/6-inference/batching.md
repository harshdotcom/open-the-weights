---
title: Many people, one pass
lead: "The weights are fetched for one token anyway. Let thirty people use them on the same trip, and thirty people cost little more than one."
docs: Mastering LLM Techniques, Inference Optimization | https://developer.nvidia.com/blog/mastering-llm-techniques-inference-optimization/
---
::: strip
```fig h=250 alt="One person: the table of weights meets a single column. The cores are nearly idle."
t(180, 26, 'alone', {b:true}); const W = range(7, i => range(7, j => Math.sin(i * 1.7 + j * 2.9)));
grid(40, 56, W, {cell:16}); grid(176, 56, range(7, i => [Math.cos(i * 2.1)]), {cell:16}); t(184, 48, 'Asha', {size:13, c:'sand'});
t(96, 190, 'weights, fetched once', {size:13, c:'soft'}); chip(236, 66, 100, 90, {nx:6, ny:5, on:1, hbm:3});
t(180, 230, '1 token for one trip', {c:'pos', b:true});
```
Alone, a person pays for the whole trip of the weights and uses each weight once.

```fig h=250 alt="Four people: the same table of weights meets four columns. More cores have work, the table was fetched only once."
t(180, 26, 'together', {b:true}); const W = range(7, i => range(7, j => Math.sin(i * 1.7 + j * 2.9)));
grid(40, 56, W, {cell:16}); grid(164, 56, range(7, i => range(4, j => Math.cos(i * 2.1 + j * 1.3))), {cell:16}); t(196, 48, '4 people', {size:13, c:'sand'});
t(96, 190, 'weights, fetched once', {size:13, c:'soft'}); chip(240, 66, 100, 90, {nx:6, ny:5, on:4, hbm:3});
t(180, 230, '4 tokens for one trip', {c:'pos', b:true});
```
Together, each fetched weight is used four times. The trip costs the same.
:::

## Use the trip four times

In [the speed limit](@speed-limit) one person could not get more than 96 tokens a second out of an H100, because all weights had to come from memory for each token. But look at what the cores do in that time: almost nothing. They wait.

So put a second person's token beside the first. Both need **the same weights**. The weights arrive once and are used twice. This is a **batch**: a table with one column (or row) for each person.

Here is the layer of half a gigabyte again, now with more and more people.

```python run vary
import time, torch

torch.set_grad_enabled(False); torch.set_num_threads(1)
layer = torch.randn(8000, 16000)              # 0.5 GB of weights

def fastest(job):
    times = []
    for _ in range(9):
        start = time.perf_counter(); job()
        times.append(time.perf_counter() - start)
    return min(times) * 1000

for people in (1, 4, 32):
    tokens = torch.randn(16000, people)
    ms = fastest(lambda: layer @ tokens)
    print(f"{people:2} people: {ms:4.0f} ms, {ms / people:5.1f} ms each")
```

Thirty-two times the work in about three times the time. The fetching is shared.

## Minnow answers a crowd

In the model nothing changes. Everything you wrote so far already takes a table with several rows. Each row has its own text and its own cache, and no row can see another one.

```python run vary
import time, torch
from corpus import FRIENDS
from minnow import load, tokenizer

torch.set_grad_enabled(False)
m, tok = load(), tokenizer()
start = tok.encode("One morning, Ravi").ids
for people in (1, 2, 4, 8, 16, 32):
    best = 9
    for _ in range(8):
        new, cache = torch.tensor([start] * people), m.empty_cache()
        t0 = time.perf_counter()
        for _ in range(30):
            new = m(new, cache)[:, -1:].argmax(-1)
        best = min(best, time.perf_counter() - t0)
    print(f"{people:2} people {30 / best:5.0f} tokens/s each,"
          f" {people * 30 / best:6.0f} together")
```

```fig w=720 h=250 alt="Two curves against the number of people. Together: from 1,011 to 15,964 tokens a second. Each person: from 1,011 down to 499." cap="The run above as two curves. With 32 people the total is 16 times higher, and each person still gets half the speed."
const n = [1, 2, 4, 8, 16, 32], each = [1011, 1020, 935, 828, 716, 499], all = [1011, 2040, 3738, 6627, 11451, 15964], xt = [[1, '1'], [8, '8'], [16, '16'], [32, '32']];
plot(70, 40, 260, 150, [{p:n.map((v, i) => [v, all[i]]), c:'pos', dots:true}], {xt, yt:[[0, '0'], [8000, '8k'], [16000, '16k']], y0:0, y1:16500, xl:'people in the batch', yl:'tokens a second, all together'});
plot(430, 40, 260, 150, [{p:n.map((v, i) => [v, each[i]]), c:'neg', dots:true}], {xt, yt:[[0, '0'], [500, '500'], [1000, '1k']], y0:0, y1:1100, xl:'people in the batch', yl:'tokens a second, for each person'});
```

Two honest remarks. Minnow is tiny, so what its batch shares is mostly the fixed cost of starting each calculation, and on a large model it is the fetching of weights. The shape of the curves is the same. And each person does get slower, because 32 tokens still need more calculation than one.

::: hand How far can it go?
A model of 8 billion weights in 16 bits on an H100. [Fetching takes 4.8 ms, calculating takes 0.016 ms for each token](@two-phases). At how many people does calculating take as long as fetching? Each person has a conversation of 8,192 tokens, which is a [cache](@cache-size) of 1.2 GB in a model like Qwen3-8B, and the card has 80 GB. Which limit comes first?
---
4.8 / 0.016 = 300 people before the calculation takes over. But memory: 80 - 16 = 64 GB for caches, and 64 / 1.2 = 53 people. **The memory for caches is the first limit**, long before the cores are busy. (Each cache must be read too, which lowers the speed further. That is why the real curve bends earlier.)
:::

## Texts of different length

A table needs rows of equal length, but people write long and short questions. The simple cure is **padding**: fill the short rows with a token that means nothing.

```python run hl=9-10
import torch
from minnow import load, tokenizer

torch.set_grad_enabled(False)
m, tok = load(), tokenizer()
rows = [tok.encode(s).ids for s in
        ("Zoya is a", "Kabir was hungry. Dev gave Kabir some")]
longest = max(map(len, rows))
table = torch.tensor([r + [0] * (longest - len(r)) for r in rows])
scores = m(table)
for i, r in enumerate(rows):
    right = tok.decode([int(scores[i, len(r) - 1].argmax())])
    last = tok.decode([int(scores[i, -1].argmax())])
    print(f"length {len(r):2}  at its own end: {right!r:6}"
          f"  at the end of the table: {last!r}")
print(f"wasted cells: {(table.numel() - sum(map(len, rows))) / table.numel():.0%}")
```

::: trap Reading the score behind the padding
The short row was asked at the end of the table, after 13 empty tokens, and it answers something else. No error appears. Read each row at **its own** last token, or pad on the left and mark the empty cells as invisible. Libraries do this for you if you give them the attention mask.
:::

Padding wastes work, and there is a worse waste: people whose answer is finished must wait for the longest one. The next lesson, [Fill the empty seat](@continuous-batching), removes both.

::: quiz A server goes from 1 to 16 people in a batch. What does each person notice?
- [ ] Their answer comes 16 times slower
- [x] Their stream is somewhat slower, and the total is many times higher
- [ ] Their answer gets worse, because attention is shared
---
Rows do not see each other, so the text is the same. The weights are fetched once per pass, so 16 people cost far less than 16 times one.
:::

::: recap
- Writing for one person leaves the cores idle while the weights travel.
- A batch uses each fetched weight once per person. Total speed rises, each stream slows a little.
- The room for caches usually ends the growth before the cores do.
- Rows of different length need padding, and care about where you read the score.
:::
