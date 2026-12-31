---
title: From scores to chances
lead: "The model ends with raw scores that can be anything, even negative. Softmax turns them into chances that sum to 1, and you can do it with a pocket calculator."
docs: torch.nn.functional.softmax | https://docs.pytorch.org/docs/2.16/generated/torch.nn.functional.softmax.html
---
::: strip
```fig h=260 alt="Scores 2, 1 and minus 1 become 7.39, 2.72 and 0.37, and then 70.5, 25.9 and 3.5 percent."
t(180, 26, 'three small steps', {b:true});
t(62, 58, 'score', {size:14, c:'soft'}); t(170, 58, 'e to the score', {size:14, c:'soft'}); t(296, 58, 'share', {size:14, c:'soft'});
[['2', '7.39', 70.5], ['\u22121', '0.37', 3.5], ['1', '2.72', 25.9]].sort((a, b) => b[2] - a[2]).forEach(([s, e, p], i) => { const y = 74 + i * 48; box(36, y, 52, 34, s, {mono:true, size:17, fill:s[0] === '\u2212' ? 'neg' : 'pos'}); arrow([94, y + 17], [132, y + 17]); box(138, y, 64, 34, e, {mono:true, size:16}); arrow([208, y + 17], [250, y + 17]); t(296, y + 23, p.toFixed(1) + '%', {mono:true, size:17, b:true, c:'hot'}); });
t(170, 238, 'sum 10.48', {mono:true, size:14, c:'soft'}); t(296, 238, 'sum 100%', {mono:true, size:14, c:'soft'});
```
Raise, add up, divide. A negative score becomes a small chance, never a negative one. (The shares are rounded.)

```fig h=260 alt="The curve of e to the power of x: always above zero, and each step of one to the right makes it 2.7 times higher."
const q = plot(50, 46, 280, 156, [{p:range(41, i => [-2 + i * .1, Math.exp(-2 + i * .1)]), c:'pos'}], {y0:0, y1:8, xt:[[-2,'\u22122'],[-1,'\u22121'],[0,'0'],[1,'1'],[2,'2']], yt:[[0,'0'],[4,'4'],[8,'8']], xl:'score', yl:'e to the score'});
for (const v of [-2, -1, 0, 1, 2]) dot(...q.at(v, Math.exp(v)), 4.5, 'hot');
t(150, 74, 'one point more\nis 2.7 times higher', {size:14, c:'hot'});
```
Why this curve? It is never negative, and equal steps in score give equal factors in chance.
:::

## Logits, the raw scores

At the end of Minnow stand 512 numbers, one for each token. They are called **logits**, or raw scores. They come from [dot products](@vectors), so they can be large, small or negative. Alone, a logit of 11.4 says nothing. It only counts against the others.

```python run
import torch
from minnow import load, tokenizer

m, tok = load(), tokenizer()
scores = m(torch.tensor([tok.encode("Asha was").ids]))[0, -1].detach()
for s, i in zip(*scores.topk(4)):
    print(f"{tok.decode([int(i)]):8} {s:6.2f}")
print(f"lowest   {scores.min():6.2f}")
print("below zero:", int((scores < 0).sum()), "of", len(scores))
```

We need chances: never below zero, and together exactly 1. **Softmax** does this in three steps.

1. Raise the number e (about 2.718) to the power of each score. This is always above zero.
2. Add up the results.
3. Divide each result by the sum.

::: hand Scores 2, 1 and 0
Use e² = 7.39, e¹ = 2.72 and e⁰ = 1. What are the three chances?
---
The sum is 7.39 + 2.72 + 1 = 11.11.

- 7.39 / 11.11 = 0.665
- 2.72 / 11.11 = 0.245
- 1 / 11.11 = 0.090

Together 1.000. The highest score gets the highest chance, but the others stay possible.
:::

```python run type
import math, torch

def softmax(scores):
    raised = [math.exp(s) for s in scores]
    return [r / sum(raised) for r in raised]

print([round(p, 3) for p in softmax([2, 1, 0])])
print([round(p, 3) for p in torch.tensor([2., 1., 0.]).softmax(-1).tolist()])
print([round(p, 3) for p in softmax([102, 101, 100])])
```

The last line shows an important fact: adding 100 to every score changes nothing.

::: idea Only the differences count
One point more in score means 2.7 times the chance. Three points more mean about 20 times. The absolute height of the scores does not matter.
:::

## Sharper or flatter

Divide all scores by a number **before** softmax, and you change how sure the model seems. This number is called the **temperature**.

::: predict The scores are 2, 1 and 0. What happens to the best chance (0.665) when you divide by 0.5, and by 2?
```python run
import torch

scores = torch.tensor([2., 1., 0.])
for t in (0.5, 1, 2):
    p = (scores / t).softmax(-1)
    print(f"divided by {t:<4}", [round(x, 3) for x in p.tolist()])
```
---
Dividing by 0.5 doubles the differences, so the best one takes almost everything. Dividing by 2 halves them, and the chances move closer together. The order never changes. You use this in [Pick a token](@sampling).
:::

::: trap A chance is not the truth
A chance of 0.99 means: the model expects this token nearly every time, judging by the texts it was trained on. It does not mean that the statement is right in 99% of cases. Nobody called Sunil lives in Neelpur:

```python run
import torch
from minnow import load, tokenizer, say

m, tok = load(), tokenizer()
p = m(torch.tensor([tok.encode("Sunil is a").ids]))[0, -1].softmax(-1)
print(f"{p.max().item():.3f}", say(m, tok, "Sunil is a", 8))
```

A new name, no knowledge at all, and still the model is almost certain.
:::

::: exercise When the numbers get too large
Your softmax fails for the scores 1000, 999 and 998. Try it, then repair it with the fact that only differences count.
---
```python run
import math

scores = [1000, 999, 998]
try:
    print(math.exp(scores[0]))
except OverflowError as problem:
    print("e to the 1000:", problem)

top = max(scores)
raised = [math.exp(s - top) for s in scores]
print([round(r / sum(raised), 3) for r in raised])
```
Subtract the highest score first. The largest power is then e⁰ = 1, and nothing can overflow. Libraries such as PyTorch take care of this for you.
:::

::: quiz Two tokens have the scores 5 and 5, all others are far below. What are their chances?
- [ ] 5% each
- [x] About 50% each
- [ ] Both 100%, because both have the highest score
---
Equal scores give equal chances, and the chances must sum to 1. The value 5 itself does not matter: 50 and 50 would give the same result.
:::

::: recap
- Logits are raw scores, one for each token of the vocabulary.
- Softmax: e to the score, then divide by the sum.
- Only differences count. Dividing by a temperature makes them larger or smaller.
:::
