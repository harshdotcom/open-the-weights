---
title: Every word may look back
lead: "The word \"some\" can be followed by rice, soup or nuts. You watch a model look back at the right name, and see that this look is only a weighted mix."
docs: Attention Is All You Need | https://arxiv.org/abs/1706.03762
---
::: strip
```fig h=250 alt="After the word some alone, Minnow spreads its guess over seven pieces of food names."
t(180, 24, 'It sees only "some"', {b:true});
bars(24, 38, [['c', .21], ['s', .19], ['bread', .187], ['ri', .162], ['n', .092], ['ma', .066], ['h', .044]].map(([a, v]) => [a, v, 'neg']), {w:170, lw:78, rh:28, max:1, fmt:v => (v * 100).toFixed(0) + '%', mono:true});
```
One word alone. Cheese? Soup? Rice? Minnow can only spread its bets over the foods of the village.

```fig h=250 alt="With the whole sentence visible, the word some takes most of its attention from the name Asha right before it, and Minnow expects mangoes."
const a = R.attention['Asha was hungry. Ravi gave Asha some'], sh = a.heads['4.1'][11], rows = [[0, 4], [4, 8], [8, 12]];
t(180, 24, 'It may look back', {b:true});
let P = [];
rows.forEach(([f, e], r) => { let x = 24; for (let i = f; i < e; i++) { const s = a.tokens[i].replace(' ', '\u00b7'), W = textWidth(s, 16, true) + 16, y = 46 + r * 56;
  if (i === 11) box(x, y, W, 32, s, {fill:'hot', mono:true, size:16}); else { heat(sh[i], 1, x, y, W, 32, 5); t(x + W / 2, y + 21, s, {mono:true, size:16, c:sh[i] > .5 ? 'on' : 'ink'}); }
  P[i] = [x + W / 2, y]; x += W + 6; } });
arrow([P[11][0], 157], [P[10][0], 157], {bend:.45, c:'hot'});
t(P[10][0], 212, '95%', {mono:true, c:'pos'}); t(180, 240, 'next: "ma", the start of "mangoes"', {size:14, c:'sand'});
```
Now "some" can look at the words before it. One part of Minnow puts 95% of its look on the end of "Asha", and Asha likes mangoes.
:::

## The same word, a different meaning

In [the embedding table](@embeddings) every token has one row of numbers, always the same. The row of " some" can't know who is hungry. That is in other words of the sentence.

So each token needs a way to fetch something from the tokens before it. That way is called **attention**. Test that it matters: change only the name.

```python run
from minnow import load, tokenizer, say

m, tok = load(), tokenizer()
for name in ["Asha", "Ravi", "Meera", "Zoya"]:
    print(say(m, tok, f"gave {name} some", 3))
```

The last token is " some" each time, yet the next piece fits the person: mangoes, rice, honey, soup. Something carried the name over to the place where the guess is made.

## A look-up that takes a bit of everything

When you look up a word in a dictionary, you find one entry or none. Attention is softer. It gives **every** earlier token a share, the shares add up to 1, and it returns the mix.

::: hand Mix three notes
Three tokens hold the notes 10, 20 and 100. The shares are 0.5, 0.3 and 0.2. What does the look-up return? And with the shares 0, 0 and 1?
---
0.5 x 10 + 0.3 x 20 + 0.2 x 100 = 5 + 6 + 20 = **31**.

With 0, 0 and 1 it returns 100, the third note and nothing else. A hard look-up is a special case of the soft one.
:::

In a real model a note is a list of numbers, not one number. The sum stays the same: each list times its share, then added. The shares come out of a [softmax](@softmax), so none is ever exactly zero.

Why soft? Because a small change in the shares gives a small change in the result. Training needs that: it improves a model by many tiny changes. A hard choice between two words would jump.

## Read the shares of a real model

Minnow keeps its shares if you hand it an empty list. It has four blocks with four looks (**heads**) each, so there are 16 different sets.

```python run hl=6,9
from minnow import load, tokenizer
import torch

m, tok = load(), tokenizer()
ids = tok.encode("Asha was hungry. Ravi gave Asha some").ids
keep = []
m(torch.tensor([ids]), keep=keep)

shares = keep[3][0, 0, -1]          # block 4, head 1, last token
for i, s in zip(ids, shares):
    print(f"{tok.decode([i]):8} {s:.2f} {'#' * int(s * 30)}")
print("sum", round(shares.sum().item(), 3))
```

"Asha" stands in the sentence twice, and Ravi is there too. The head picks the person who **receives** the food. (A share of 0.00 is a small number, rounded.) Nobody wrote that rule. It grew during training because it made the guesses better.

::: widget attention-map
Choose a block and a head, then press a token. The brighter an earlier token, the larger its share.
:::

::: trap "The model looked there, so that is the reason"
A share tells you how much was taken from a token. It does not tell you **what** was taken, or whether a later part used it. And a token far along has already mixed in things from its neighbours: "sha" at the end of a name carries more than three letters. A bright cell is a good question to ask, not an answer. You test causes in [Open the box](@look-inside).
:::

::: exercise Swap the two people
Guess the next piece after "Asha gave Ravi some" and after "Ravi gave Asha some". The words are the same, only the order differs. Then run it.
---
```python run
from minnow import load, tokenizer, say

m, tok = load(), tokenizer()
for text in ["Asha gave Ravi some", "Ravi gave Asha some"]:
    print(say(m, tok, text, 3))
```
Rice for Ravi, mangoes for Asha. So the shares depend on more than which words are there. Order has to come in as well, and [Turn, don't count](@positions) shows how.
:::

::: quiz A token gives the shares 0.7, 0.2 and 0.1 to three earlier tokens. What does it take from them?
- [ ] Only the note of the first one, because 0.7 is the largest
- [x] A mix of all three notes, with most from the first
- [ ] The average of the three notes
---
Every note comes in with its share as weight. The largest share dominates, but the others still count. An average would mean equal shares.
:::

::: recap
- A token alone is ambiguous. Attention lets it fetch what it needs from earlier tokens.
- The fetch is a weighted sum. The weights are positive and add up to 1.
- Which token gets how much is learned, not programmed.
- Large shares show where a head looked, not why the model answered.
:::
