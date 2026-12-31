---
title: Read once, then write
lead: "Every answer has two parts that behave like two different machines: reading your question, and writing the reply. You will time both."
docs: Mastering LLM Techniques, Inference Optimization | https://developer.nvidia.com/blog/mastering-llm-techniques-inference-optimization/
---
::: strip
```fig h=240 alt="One answer on a time line: one block for reading a thousand tokens, then many short blocks, one for each new token."
t(180, 26, 'one answer, in time', {b:true});
const u = 316 / 51; let x = 22;
box(x, 74, 16.2 * u - 2, 62, 'read\n1,000', {fill:'pos'}); x += 16.2 * u;
for (let i = 0; i < 7; i++) { box(x, 74, 4.8 * u - 2, 62, String(i + 2), {fill:'neg', size:14}); x += 4.8 * u; }
t(72, 58, 'prefill', {c:'pos'}); t(228, 58, 'decode', {c:'neg'});
under(22, 144, 120, '16 ms', {c:'pos'}); under(124, 144, 151, '5 ms', {c:'neg'});
arrow([22, 200], [338, 200], {c:'soft'}); t(338, 222, 'time', {a:'end', c:'soft', size:13});
```
Drawn to scale for a model of 8 billion weights on one H100 (worked out below). A thousand tokens are read in the time that three or four are written.

```fig h=240 alt="Reading multiplies the table of weights with many columns at once. Writing multiplies the same table with one column."
const W = range(6, i => range(5, j => Math.sin(i * 2.3 + j * 1.7)));
t(92, 26, 'reading', {b:true, c:'pos'}); t(268, 26, 'writing', {b:true, c:'neg'});
grid(18, 62, W, {cell:15}); grid(104, 62, range(5, i => range(5, j => Math.cos(i * 1.9 + j))), {cell:15});
grid(212, 62, W, {cell:15}); grid(300, 62, range(5, i => [Math.cos(i * 1.9 + 4)]), {cell:15, hl:range(5, i => [i, 0])});
t(55, 176, 'weights', {size:13, c:'soft'}); t(142, 176, 'all tokens', {size:13, c:'soft'}); t(248, 176, 'weights', {size:13, c:'soft'}); t(312, 176, '1 token', {size:13, c:'hot'});
t(180, 216, 'the same weights are fetched both times', {size:14});
```
Reading puts all tokens through the weights together. Writing sends one token, and must fetch every weight again for it.
:::

## Why there are two parts

When your question arrives, all its tokens are known. The model can calculate them side by side, in one pass. This part is called **prefill**. The last position of that pass already gives the first token of the answer.

From there nothing can be done side by side. Token 8 of the answer depends on token 7, and token 7 does not exist yet. So the model runs once for each new token. This part is called **decode**.

::: steps From question to answer
```fig w=360 h=190 alt="Three tokens enter the model together."
const p = tokens(38, 24, ['Zoya', ' is', ' a']); box(38, 82, 280, 42, 'the model, pass 1', {c:'pos'}); p.forEach(q => arrow([q.b[0], 56], [q.b[0], 80])); t(180, 166, 'three tokens go in together', {c:'soft'});
```
Prefill. The whole question goes through all the blocks in one pass.

```fig w=360 h=190 alt="The score of the last position gives the first new token, do."
const p = tokens(38, 24, ['Zoya', ' is', ' a']); box(38, 82, 280, 42, 'the model, pass 1', {c:'pos'}); p.forEach(q => arrow([q.b[0], 56], [q.b[0], 80])); arrow([p[2].b[0], 126], [p[2].b[0], 148], {c:'hot'}); tokens(p[2].x - 5, 150, [' do'], {hl:[0]}); t(196, 170, 'first new token', {a:'start', c:'hot', size:14});
```
Only the last position is needed now. It gives the first token of the answer.

```fig w=360 h=190 alt="Only the new token goes in; the first three are in memory. The next token comes out."
const p = tokens(38, 24, ['Zoya', ' is', ' a', ' do'], {hl:[3]}); box(38, 82, 280, 42, 'the model, pass 2', {c:'neg'}); arrow([p[3].b[0], 56], [p[3].b[0], 80], {c:'hot'}); arrow([p[3].b[0], 126], [p[3].b[0], 148]); tokens(p[3].b[0] - 11, 150, ['c']); t(38, 160, 'the first three\nare remembered', {a:'start', c:'neg', size:14});
```
Decode. Only the new token goes in. The model has kept notes about the older ones.

```fig w=360 h=190 alt="Each following pass brings one token: t, then or, then a full stop."
['c', 't', 'or', '.'].forEach((s, i) => { const x = 40 + i * 78; box(x, 72, 62, 40, 'pass ' + (i + 2), {c:'neg', size:14}); tokens(x + 31 - (s.length * 9 + 14) / 2, 22, [s]); arrow([x + 31, 70], [x + 31, 55]); if (i < 3) arrow([x + 64, 92], [x + 76, 92]); }); t(180, 158, 'one pass, one token, until the end token', {c:'soft'});
```
The passes follow each other. Nobody can start pass 4 before pass 3 has chosen its token.
:::

How the model keeps those notes is the subject of [the next lesson](@kv-cache). First, feel the difference.

```python run vary
import time, torch
from corpus import stories
from minnow import load, tokenizer

torch.set_grad_enabled(False)
m, tok = load(), tokenizer()
ids = tok.encode(" ".join(stories(3))).ids[:100]

def fastest(job):
    times = []
    for _ in range(5):
        start = time.perf_counter(); job()
        times.append(time.perf_counter() - start)
    return min(times) * 1000

def together():
    m(torch.tensor([ids]), m.empty_cache())

def one_by_one():
    notes = m.empty_cache()
    for t in ids:
        m(torch.tensor([[t]]), notes)

print(f"100 tokens together   {fastest(together):6.1f} ms")
print(f"100 tokens one by one {fastest(one_by_one):6.1f} ms")
```

Same tokens, same weights, same final scores. The only difference is how many go through together. (Minnow is so small that most of the extra time is the fixed cost of starting 100 passes instead of one. In a large model the gap has another reason, and that one matters more.)

## Two different limits

To see that reason, follow one pass of a large model on a GPU. It has two kinds of work. It must **fetch** the weights from its memory to its calculators, and it must **calculate**: about two operations, a multiplication and an addition, for each weight and each token.

::: hand Which one takes longer?
A dense model has 8 billion weights in 16 bits, so 16 GB. An H100 can fetch 3,350 GB and do 990 trillion operations in a second ([data sheet](https://www.nvidia.com/en-us/data-center/h100/), read on 31 December 2026; 990 is half of the figure NVIDIA gives "with sparsity"). Find the time to fetch and to calculate, for 1 token and for 1,000.
---
Fetching is the same in both cases: 16 / 3,350 = **4.8 ms**. The weights come once for each pass.

Calculating one token takes 2 x 8 billion = 16 billion operations: **0.016 ms**. For 1,000 tokens it is **16 ms**.

- Writing 1 token: 4.8 ms of fetching, 0.016 ms of calculating. The calculators wait 99.7% of the time.
- Reading 1,000 tokens: 4.8 ms of fetching, 16 ms of calculating. Now the memory waits.

The two are equal at about 300 tokens in one pass. These are best cases from a data sheet, and real passes are slower.
:::

::: idea Two machines in one
Reading is limited by how fast the GPU **calculates**. Writing is limited by how fast it **remembers**. Almost every trick in this part helps one of the two, so ask first which one you want to speed up.
:::

::: trap "The answer is slow, so the GPU needs more computing power"
For one person who waits for a long answer, more operations a second change almost nothing. The GPU spends its time fetching weights. Buy or rent memory speed for that job. How much you need is worked out in [The speed limit](@speed-limit).
:::

::: exercise Two jobs
Job A: turn a contract of 20,000 tokens into one word, "safe" or "unsafe". Job B: turn one sentence into a story of 2,000 tokens. Which part takes most of the time in each, and which number on the data sheet do you look at?
---
A is almost all reading: 20,000 tokens in, one or two out. Look at the operations per second. B is almost all writing: about 2,000 passes with one token in each. Look at the memory bandwidth.
:::

::: quiz Which pass gives the first token of the answer?
- [ ] A special pass between reading and writing
- [x] The pass that reads the question
- [ ] The first decode pass, after the question was read
---
The scores at the last position of the prompt are already the probabilities for the next token. So the wait before the first word is mostly the time for reading.
:::

::: recap
- Prefill: all tokens of the prompt in one pass. It ends with the first new token.
- Decode: one pass for each further token, one after the other.
- Reading is held back by calculation, writing by memory speed.
:::
