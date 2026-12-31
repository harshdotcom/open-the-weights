---
title: No peeking at the answer
lead: "A token may only look at itself and at what came before. That one rule turns every text into a stack of exercises with the answers included."
docs: Attention Is All You Need | https://arxiv.org/abs/1706.03762
---
::: strip
```fig h=270 alt="A square of scores with one row for each token. The upper right half is empty, because later tokens are hidden."
const wd = ['Zoya', 'is', 'a', 'doc', 'tor'];
grid(76, 44, wd.map((_, i) => wd.map((_, j) => j <= i ? .75 - (i - j) * .13 : null)), {cell:42, max:1, rl:wd, cl:wd});
t(322, 120, 'the\nfuture,\nhidden', {size:14, c:'soft'});
```
One row for each token that looks. The empty half is the future. Row 3 may use "Zoya", "is" and "a", nothing more.

```fig h=270 alt="One sentence of five tokens gives four exercises: from Zoya guess is, from Zoya is guess a, and so on."
const wd = ['Zoya', 'is', 'a', 'doc', 'tor'];
t(180, 24, 'one sentence, four exercises', {b:true});
range(4).forEach(i => { const y = 44 + i * 54; tokens(14, y, wd.slice(0, i + 2), {hl:[i + 1], size:15, gap:4}); });
t(346, 66, 'guess "is"', {a:'end', size:14, c:'soft'}); t(346, 120, 'guess "a"', {a:'end', size:14, c:'soft'});
```
Because nobody can peek, each row is an honest exercise. The yellow token is the answer.
:::

## What would go wrong without it

A model learns by guessing the next token of real texts. If the token "a" could look one step ahead, it would see "doc" standing there and copy it. The guess would be perfect and the model would learn nothing. Later, while writing, there is no next token to copy.

So the scores that point into the future are removed. This is the **causal mask**: causes come before effects.

## Minus infinity, then softmax

Remove means: set the score to minus infinity before the softmax. Since e to the power of minus infinity is 0, the share is exactly 0, and the other shares still add up to 1.

These are the scores of the three tokens from the [last lesson](@queries-keys).

```python run hl=5-6
import torch

scores = torch.tensor([[0., 2., 4.], [2., 2., 2.], [4., 2., 0.]])
print("open:\n", (scores / 2 ** 0.5).softmax(-1).round(decimals=2))
future = torch.ones(3, 3, dtype=torch.bool).triu(1)
masked = scores.masked_fill(future, float("-inf"))
print("masked:\n", (masked / 2 ** 0.5).softmax(-1).round(decimals=2))
```

`triu(1)` marks the triangle above the diagonal. The first token can only look at itself, so its share is 1. The last row did not change, because the last token has no future.

::: hand One row, one hidden score
A row has the scores 2, 2 and 9. The 9 belongs to a later token. What are the shares?
---
The 9 becomes minus infinity, so only 2 and 2 are left. They are equal, so the shares are **0.5, 0.5 and 0**. How large the hidden score was does not matter.
:::

## The past never changes

If no token looks ahead, then adding or changing words at the end can't change anything that was calculated before. Test it on Minnow.

```python run
from minnow import load, tokenizer
import torch

m, tok = load(), tokenizer()
a = tok.encode("Ravi has a brown dog").ids
b = tok.encode("Ravi has a brown hen").ids
with torch.no_grad():
    A, B = m(torch.tensor([a]))[0], m(torch.tensor([b]))[0]

for i in range(min(len(a), len(b))):
    gap = (A[i] - B[i]).abs().max().item()
    left, right = tok.decode([a[i]]), tok.decode([b[i]])
    print(f"{left:7} {right:7} difference {gap:.4f}")
```

All results up to the word that differs are the same. This looks like a small detail, but two large savings rest on it. While writing, the model can keep old results and never calculate them again ([the KV cache](@kv-cache)). And while training, it can do all rows at once.

## Every position is an exercise

One run over a text of 100 tokens gives 99 guesses, each with its correct answer. No person has to label anything: the next token **is** the label.

```python run
from minnow import load, tokenizer
import torch

m, tok = load(), tokenizer()
ids = tok.encode("Zoya is a doctor.").ids
with torch.no_grad():
    chance = m(torch.tensor([ids]))[0].softmax(-1)

for i in range(len(ids) - 1):
    seen, best = tok.decode(ids[:i + 1]), int(chance[i].argmax())
    print(f"{seen:14} best guess {tok.decode([best])!r:8}"
          f" right one {tok.decode([ids[i + 1]])!r:6}"
          f" {chance[i, ids[i + 1]]:.2f}")
```

At the start Minnow can't know what the story will say, and its chances are spread. After "Zoya is a" it is nearly sure. Training makes the numbers in the last column larger, over all positions at once. That is the subject of [part 3](@loss).

::: trap Setting the shares to zero after the softmax
Then the row no longer adds up to 1: with scores 2, 2 and 9 the two honest shares would be about 0.001 each. Worse, the future has leaked, because it made those shares small. Mask first, softmax second.
:::

::: deep Models without this mask
Models such as BERT let every word look both ways. They are good for sorting, searching and comparing texts, where the whole text is there from the start. They can't write a text from left to right in the way you saw here. Some newer models use a mixture: a block of words that may look at each other, one block after the other. You meet one in [Other shapes](@other-shapes).
:::

::: exercise Count the exercises
Minnow was trained with rows of 96 tokens, 32 rows in each step, and each token had its answer. It took 5,000 steps. How many guesses is that? And how many model runs would it take if each run gave only one guess?
---
```python run
guesses = 96 * 32 * 5000
print(f"{guesses:,} guesses in 5,000 runs")
print(f"{guesses:,} runs, if each gave one guess")
```
The mask makes one run worth 3,072 guesses. Without it, training on long texts would be far too slow.
:::

::: quiz A text has 50 tokens. How many tokens can token number 20 look at?
- [ ] 50, all of them
- [ ] 19, only the ones before it
- [x] 20, the ones before it and itself
---
A token may look at itself too. That is the diagonal of the square. Often a head takes a good part from the token itself.
:::

::: recap
- Scores that point to later tokens become minus infinity before the softmax.
- Old results never change when the text grows.
- Each position is its own exercise, and the next token is the answer. No labels are needed.
:::
