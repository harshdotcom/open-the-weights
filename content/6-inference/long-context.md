---
title: When the text gets long
lead: "\"One million tokens\" on a model card is a promise with three lines of small print: memory, time, and whether the model still finds what you put in."
docs: Lost in the Middle | https://arxiv.org/abs/2307.03172; KIVI (small caches) | https://arxiv.org/abs/2402.02750
---
::: strip
```fig h=250 alt="Loss of Minnow by position in a long text: low up to 96 tokens, then it jumps and stays high."
t(180, 24, 'Minnow reads on and on', {b:true});
plot(50, 56, 286, 126, [{p:[[24, 0.4], [72, 0.31], [120, 0.85], [168, 2.2], [216, 2.87], [264, 3.04], [312, 3.27], [360, 3.15], [408, 3.21], [456, 3.33]], c:'pos'}], {x0:0, x1:480, y0:0, y1:4, xt:[[0, '0'], [96, '96'], [240, '240'], [480, '480']], yt:[[0, '0'], [2, '2'], [4, '4']], xl:'position in the text', yl:'loss'});
line(50 + 286 * .2, 42, 50 + 286 * .2, 182, {c:'hot', dash:true}); t(116, 49, 'training pieces ended here', {a:'start', c:'hot', size:13.5});
```
Minnow was trained on pieces of 96 tokens. You can give it more, and no error appears. It stops understanding.

```fig h=250 alt="Two ways the work grows: each token through the weights grows in a line, comparing all tokens with each other grows as a square."
t(180, 24, 'work for reading, 8B model', {b:true});
plot(50, 56, 286, 126, [{p:range(21, i => [i * 5, i * 5 * 16.38 / 1000]), c:'neg'}, {p:range(21, i => [i * 5, (i * 5) ** 2 * 294.912 / 1e6]), c:'pos'}], {x0:0, x1:100, y0:0, y1:3.2, xt:[[0, '0'], [50, '50k'], [100, '100k']], yt:[[0, '0'], [1, '1'], [2, '2'], [3, '3']], xl:'tokens in the prompt', yl:'million billion operations'});
t(268, 74, 'comparing', {a:'end', c:'pos', size:14}); t(330, 160, 'weights', {a:'end', c:'neg', size:14});
```
Twice the text means twice the work in the weights, but four times the comparisons. For long texts the comparisons win.
:::

## The limit is learned

A context length is not a wall in the program. [Positions](@positions) can be calculated for any number. The question is whether the model has ever **seen** such distances in training. Measure it: join many stories to one long text, and look at the loss at each position.

```python run
import torch
import torch.nn.functional as F
from corpus import stories
from minnow import load, tokenizer

torch.set_grad_enabled(False)
m, tok = load(), tokenizer()
ids = [t for s in stories(300, seed=99) for t in tok.encode(s).ids + [0]]
rows = torch.tensor([ids[i * 480:i * 480 + 481] for i in range(24)])
loss = F.cross_entropy(m(rows[:, :-1]).flatten(0, 1),
                       rows[:, 1:].flatten(), reduction="none")
loss = loss.view(24, -1).mean(0)
for a in range(0, 480, 48):
    print(f"tokens {a:3} to {a + 47:3}: loss {loss[a:a + 48].mean():.2f}")
```

Up to 96 it is as good as ever. Behind that it falls apart, without a warning. Makers of large models train on long texts in a last phase, and stretch the angles of the positions, to move this limit. The number on the card is where they say it still works.

## What a long prompt costs

**Memory.** [The cache](@cache-size) grows with each token. Qwen3-8B keeps 147 KB per token, so its full 40,960 tokens take 6 GB, for one person. At that rate, a million tokens would need 147 GB.

**Time before the first word.** The prompt must be [read](@two-phases). Each token goes through the weights, and each token is compared with all tokens before it.

```python run
def work(n, weights=8.19e9, layers=36, heads=32, size=128):
    through_weights = 2 * weights * n
    pairs = n * n / 2
    # one multiply and add for the score, one for the mix
    comparing = pairs * layers * heads * size * 4
    return through_weights, comparing

for n in (1_000, 10_000, 40_000):
    w, c = work(n)
    print(f"{n:6,} tokens: {(w + c) / 1e12:5.0f} trillion operations,"
          f" {c / (w + c):3.0%} for comparing,"
          f" at best {(w + c) / 990e12:5.2f} s on an H100")
```

**Slower writing.** For each new token the [whole cache is read](@speed-limit).

The sum is for a model built like Qwen3-8B. 40 times more text needs almost 70 times more work. With a prompt of a few hundred thousand tokens, a person waits for many seconds even on a very good GPU, unless its beginning was [read before](@paged-cache).

## Does it find the sentence?

That a text fits does not mean that every part of it is used equally well. In 2023 the paper "Lost in the Middle" placed the answer at different points of a long input. The models did best when it stood near the beginning or the end, and clearly worse when it stood in the middle. This held even for models built for long texts.

Models have changed since then, so do not copy the numbers of 2023. But test it for yours: hide one invented fact ("The code of the blue door is 7431") at the start, in the middle and at the end of your own kind of document, and ask for it. That is a **needle test**. It is the easiest version of the problem: finding one sentence is simpler than combining ten.

::: trap "It has a million tokens, so I send everything"
You pay for reading everything with every question, you wait longer, and the important sentence competes with a thousand others. More text can make an answer **worse**.
:::

## Five ways out

1. **Send less.** Search first, then send only the three passages that matter (retrieval, or RAG). Often this beats a long context on cost and on quality.
2. **Same document, many questions:** put it first in the prompt, so that its cache is used again.
3. **Shrink the cache:** 8 bits instead of 16, or fewer. KIVI reports 2.6 times less memory at its peak with 2 bits.
4. **Move it away:** the cache of a person who is quiet can wait in the computer's ordinary memory or on a disk, and come back later. It is slower than keeping it, and often faster than reading again.
5. **Choose a model that is built for it.** In a [sliding window](@other-shapes), most layers look back only a fixed distance: 1,024 tokens in Gemma 4 31B. In gpt-oss-120b it is every second layer, with 128 tokens. Those layers have a cache that stops growing.

::: exercise Twenty questions about one book
A book has 100,000 tokens. You ask 20 questions of 100 tokens each. Compare the tokens to be read: (a) the book with every question, nothing kept, (b) the same with prefix caching, (c) a search that sends 3 passages of 500 tokens for each question.
---
```python run
book, asks, q = 100_000, 20, 100
print(f"a) everything each time {asks * (book + q):>10,}")
print(f"b) prefix kept          {book + asks * q:>10,}")
print(f"c) search, 3 passages   {asks * (3 * 500 + q):>10,}")
```
(b) is 20 times cheaper than (a), but the cache of the whole book must stay in memory between the questions. (c) is the cheapest, and it fails when the search misses the right passage. For "What is this book about?" no three passages are enough, and you need (b).
:::

::: quiz You double the length of a very long prompt. What happens to the work of comparing tokens?
- [ ] It doubles
- [x] It becomes four times as much
- [ ] It stays the same, because of the KV cache
---
Every token is compared with every earlier one: half of n x n pairs. The cache saves repeating the work, but the first reading must do all of it once.
:::

::: recap
- A context length is learned. Beyond it, a model fails quietly.
- Long prompts cost memory, time before the first word, and slower writing.
- What fits is not always found. Do a needle test with your own documents.
- Sending less, but the right part, is usually the best cure.
:::
