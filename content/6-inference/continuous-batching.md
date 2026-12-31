---
title: Fill the empty seat
lead: "Answers have different lengths. A server that waits for the longest one leaves many seats empty. You will write the plan that does not wait."
docs: Orca, continuous batching | https://www.usenix.org/conference/osdi22/presentation/yu; vLLM optimisation guide | https://raw.githubusercontent.com/vllm-project/vllm/v0.36.0/docs/configuration/optimization.md
---
::: strip
```fig h=250 alt="Three seats served in groups. After each group, seats stay empty until the longest answer is done. 26 steps."
t(180, 26, 'wait for the group: 26 steps', {b:true}); const need = [3, 9, 2, 5, 4, 7, 2, 6, 3, 4], u = 300 / 26; let T = 0;
for (let g = 0; g < 10; g += 3) { const q = need.slice(g, g + 3), m = Math.max(...q); range(3, s => { const d = q[s]; const y = 52 + s * 46; if (d) box(40 + T * u, y, d * u - 2, 36, String(g + s + 1), {fill:'pos', size:14}); if (m - (d ?? 0) > 0) box(40 + (T + (d ?? 0)) * u, y, (m - (d ?? 0)) * u - 2, 36, '', {fill:'n', c:'soft', dash:true}); }); T += m; }
range(3, s => t(20, 75 + s * 46, String(s + 1), {c:'soft', size:14})); arrow([40, 200], [340, 200], {}); t(180, 228, 'dashed: a seat that is paid for and empty', {c:'soft', size:13.5});
```
Ten questions, three seats. Each group ends when its longest answer ends. The dashed seats do nothing.

```fig h=250 alt="The same ten questions, but a free seat takes the next question at once. 16 steps."
t(180, 26, 'fill at once: 16 steps', {b:true}); const need = [3, 9, 2, 5, 4, 7, 2, 6, 3, 4], u = 300 / 26, f = [0, 0, 0];
need.forEach((d, i) => { const s = f.indexOf(Math.min(...f)); box(40 + f[s] * u, 52 + s * 46, d * u - 2, 36, String(i + 1), {fill:'pos', size:14}); f[s] += d; });
range(3, s => t(20, 75 + s * 46, String(s + 1), {c:'soft', size:14})); arrow([40, 200], [340, 200], {}); line(40 + 16 * u, 44, 40 + 16 * u, 196, {c:'hot', dash:true}); t(40 + 16 * u + 8, 118, 'done', {a:'start', c:'hot'}); t(180, 228, 'same questions, same GPU', {c:'soft', size:13.5});
```
As soon as an answer ends, the next question takes its seat. The same work is finished ten steps earlier.
:::

## The group that waits

A [batch](@batching) works like a bus: many people for one trip. With the simple method, the bus leaves with three people and nobody may get on until the last one has got off. Somebody who needs 2 tokens holds a seat for 9 steps.

But the model works token by token. After **every** token there is a moment when a row can leave and another can enter. Rows don't depend on each other, so the others notice nothing. This is **continuous batching**. The Orca paper from 2022 called it scheduling for each iteration instead of each request, and measured 36.9 times the throughput of the older system it was compared with, at the same latency.

```python run type
need = [3, 9, 2, 5, 4, 7, 2, 6, 3, 4]    # tokens each answer needs
seats = 3

groups = [need[i:i + seats] for i in range(0, len(need), seats)]
print("wait for the group:", sum(max(g) for g in groups), "steps")

waiting, sitting, step = list(need), [], 0
while waiting or sitting:
    while waiting and len(sitting) < seats:
        sitting.append(waiting.pop(0))           # fill every free seat
    sitting = [n - 1 for n in sitting]           # one token for everybody
    sitting = [n for n in sitting if n > 0]      # who is done leaves
    step += 1
print("fill at once:      ", step, "steps")
print("cannot be better:  ", sum(need) / seats, "steps")
```

The whole idea fits in one loop: fill, one step, let go. The last line is the ideal, where no seat is ever empty. Only one step is lost. With groups, 33 of 78 seats stood empty: 42% of the places on the GPU were paid for and not used.

::: widget batching
Change the number of seats. When does waiting for the group hurt most?
:::

## The newcomer has to read first

There is one difficulty. A new person does not begin with writing. Their prompt must be [read](@two-phases) first, and a long prompt is heavy work. If the server reads 20,000 tokens in one pass, everyone who is writing stands still in that time.

::: steps A long question arrives
```fig w=360 h=200 alt="Asha and Ravi get tokens in steady rhythm."
time(14, 40, 332, [['Asha', range(9, i => [i, i + .8, 'neg'])], ['Ravi', range(9, i => [i, i + .8, 'neg'])], ['Meera', []]], {lw:62, end:9, rh:36});
```
Asha and Ravi receive tokens in a steady rhythm.

```fig w=360 h=200 alt="Meera's long prompt is read in one piece, and the others get nothing for that time."
time(14, 40, 332, [['Asha', [[0, .8, 'neg'], [1, 1.8, 'neg'], [6, 6.8, 'neg'], [7, 7.8, 'neg'], [8, 8.8, 'neg']]], ['Ravi', [[0, .8, 'neg'], [1, 1.8, 'neg'], [6, 6.8, 'neg'], [7, 7.8, 'neg'], [8, 8.8, 'neg']]], ['Meera', [[2, 5.9, 'pos', 'reads all'], [6, 6.8, 'neg'], [7, 7.8, 'neg'], [8, 8.8, 'neg']]]], {lw:62, end:9, rh:36}); t(188, 63, 'silence', {c:'hot', size:14});
```
Meera sends a long text. If it is read in one piece, the other streams stop.

```fig w=360 h=200 alt="The prompt is cut in pieces and read between the tokens of the others."
time(14, 40, 332, [['Asha', range(8, i => [i * 1.15, i * 1.15 + .8, 'neg'])], ['Ravi', range(8, i => [i * 1.15, i * 1.15 + .8, 'neg'])], ['Meera', [...range(6, i => [i * 1.15, i * 1.15 + .95, 'pos']), ...range(2, i => [6.9 + i * 1.15, 7.7 + i * 1.15, 'neg'])]]], {lw:62, end:9.2, rh:36});
```
Cut into pieces, the reading shares each pass with the writing of the others. Everyone goes on, a little slower.
:::

This is **chunked prefill**. In vLLM it is on by default whenever possible. The flag `--max-num-batched-tokens` sets how many tokens one pass may hold: small values such as 2,048 give smoother streams, large ones a faster first token and more throughput.

::: trap More seats than memory
Each seat needs room for [its cache](@cache-size), and the cache grows while the answer is written. If a server lets too many people in, it runs out in the middle. vLLM then throws somebody out and later reads their text again from the beginning. If the metric `vllm:num_preemptions` keeps rising, allow fewer people (`--max-num-seqs`), not more.
:::

::: exercise Short questions behind a long one
Four people arrive in this order and need 50, 2, 2 and 2 tokens. There are two seats. When does each of the short ones finish with groups, and when with continuous batching?
---
Groups: (50, 2), then (2, 2). The first short one is done at step 2, but the other two start only after step 50 and end at step 52.

Continuous: seat 2 is free after step 2. The short ones end at steps 2, 4 and 6. The person with 50 tokens ends at step 50 in both cases. Nobody loses anything.
:::

::: quiz When may a new question join a running batch?
- [ ] When the whole batch is finished
- [ ] When two seats next to each other are free
- [x] After any token, as soon as one seat and enough memory are free
---
The rows are independent. The only conditions are a free seat and room for one more cache.
:::

::: recap
- Answers end at different times. Waiting for the longest leaves seats empty.
- Continuous batching checks after every token: who leaves, who enters.
- Long prompts are read in pieces, so that they don't stop the others.
- vLLM, SGLang and llama.cpp's server do all this for you.
:::
