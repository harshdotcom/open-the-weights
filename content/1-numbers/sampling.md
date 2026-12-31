---
title: Pick a token
lead: "The model gives chances, and your program makes the choice. Four small settings decide whether the text is safe, lively or nonsense."
docs: The Curious Case of Neural Text Degeneration (top-p) | https://arxiv.org/abs/1904.09751; Turning Up the Heat (min-p) | https://arxiv.org/abs/2407.01082
---
::: strip
```fig h=270 alt="After Asha was: the chances of seven tokens at temperature 0.5, 1 and 2. A low temperature favours the top, a high one gives more to the others."
t(180, 24, 'Asha was ...', {b:true, c:'sand', size:17});
const L = ['there', 'proud', 'happy', 'hungry', 'sa', 'ti', 'at'], P = [[.398,.271,.248,.070,.006,.006,0],[.302,.249,.238,.126,.038,.037,.006],[.187,.170,.166,.121,.066,.065,.026]];
L.forEach((l, i) => t(66, 78 + i * 25, l, {a:'end', size:14, mono:true}));
P.forEach((p, k) => { const x = 78 + k * 94; t(x, 50, 'T = ' + [.5, 1, 2][k], {a:'start', size:14, c:'hot'}); p.forEach((v, i) => box(x, 65 + i * 25, Math.max(1.5, v * 200), 18, '', {fill:k === 1 ? 'neg' : 'pos', r:3})); });
t(180, 256, 'T is the temperature', {size:14, c:'soft'});
```
Low temperature: the favourites win. High temperature: rare tokens get their turn.

```fig h=270 alt="Three ways to cut off the tail after Asha was: top-k 3 keeps three tokens, top-p 0.9 keeps four, min-p 0.1 keeps six."
t(180, 24, 'cut off the unlikely ones', {b:true});
bars(0, 38, [['there', 30.2, 'pos'], ['proud', 24.9, 'pos'], ['happy', 23.8, 'pos'], ['hungry', 12.6, 'pos'], ['sa', 3.8, 'pos'], ['ti', 3.7, 'pos'], ['at', .6, 'neg'], ['too', .1, 'neg']], {w:100, lw:68, rh:27, mono:true, fmt:v => v + '%'});
[[3, 'top-k 3'], [4, 'top-p 0.9'], [6, 'min-p 0.1']].forEach(([n, l]) => { const y = 38 + n * 27; line(76, y, 352, y, {c:'hot', dash:true}); t(352, y - 7, l, {a:'end', size:14, c:'hot'}); });
```
Each setting draws a line. Everything below it cannot be chosen.
:::

## Always the best one?

The simplest choice is the token with the highest chance. This is **greedy** choice, or greedy decoding. It gives the same text every time, which is good for code, data and tests.

For a story it is dull, and it can get stuck: below, greedy Minnow lets Asha talk with herself. So most chat programs **sample**: they draw a token at random, where a token with chance 0.30 is drawn in about 30 of 100 cases.

```python run type
import torch
from minnow import load, tokenizer, say

m, tok = load(), tokenizer()
print("greedy:", say(m, tok, "Asha was", 24))
for seed in (1, 2, 3):
    text = say(m, tok, "Asha was", 24, temperature=1.0, seed=seed)
    print(f"seed {seed}:", text)
```

The **seed** is the start number of the random generator. The same seed gives the same text again, which you need when you hunt for an error.

## Four settings

**Temperature** divides the [scores](@softmax) before softmax. Below 1 the favourites get stronger, above 1 the rest gets a chance. 0 is the usual way to ask for greedy choice.

The other three cut off the long tail. Minnow has 512 tokens, a large model more than 100,000. Each unlikely one has a tiny chance, but together they add up, and one bad token can spoil the rest of a text.

- **top-k** keeps the k best tokens.
- **top-p** keeps the best tokens until their chances together reach p. If the model is sure, few remain. If it is unsure, many do.
- **min-p** keeps every token with at least this share of the best chance. With min-p 0.1 and a best chance of 0.30, the line is at 0.03.

```python run
import torch
from minnow import load, tokenizer

def keep(chance, top_k=0, top_p=1.0, min_p=0.0):
    p, order = chance.sort(descending=True)
    stay = p >= min_p * p[0]
    if top_k:
        stay[top_k:] = False
    stay &= p.cumsum(0) - p < top_p     # the sum BEFORE this token
    return order[stay], p[stay] / p[stay].sum()

m, tok = load(), tokenizer()
scores = m(torch.tensor([tok.encode("Asha was").ids]))[0, -1].detach()
for how in (dict(top_k=3), dict(top_p=0.9), dict(min_p=0.1)):
    ids, p = keep(scores.softmax(-1), **how)
    words = [f"{tok.decode([int(i)]).strip()} {x:.2f}" for i, x in zip(ids, p)]
    print(how, words)
```

After the cut, the remaining chances are divided by their sum, so that they make 1 again. " sa" and " ti" are the beginnings of "sad" and "tired".

::: hand Where does top-p stop?
The chances are 0.5, 0.3, 0.1, 0.06 and 0.04. Which tokens remain with top-p 0.8? And with min-p 0.1?
---
top-p 0.8: 0.5 + 0.3 = 0.8, reached with **two** tokens.

min-p 0.1: the line is 0.1 x 0.5 = 0.05. Four tokens are above it: 0.5, 0.3, 0.1 and 0.06.
:::

::: widget sampler
Set the temperature to 3 and write 20 tokens. Then set top-p to 0.80 and do it again.
:::

::: predict What does Minnow write at temperature 3, without any cut? And with min-p 0.1?
```python run
import torch
from minnow import load, tokenizer

m, tok = load(), tokenizer()
for min_p in (0, 0.1):
    g, ids = torch.Generator().manual_seed(0), tok.encode("Asha was").ids
    for _ in range(26):
        p = (m(torch.tensor([ids]))[0, -1].detach() / 3).softmax(-1)
        p[p < min_p * p.max()] = 0
        new = int(torch.multinomial(p, 1, generator=g))
        if new == 0:              # the end sign
            break
        ids.append(new)
    print(f"min-p {min_p}:", tok.decode(ids))
```
---
At temperature 3, more than half of the chance goes to tokens that make no sense here, and soon one of them is drawn. Then the text itself is strange, and the next guess gets worse. With the cut, the same temperature gives a normal little story. A high temperature needs a cut.
:::

::: trap "A low temperature makes the answer true"
It makes the answer **steady**. If the model is wrong, it will be wrong in the same way each time. And with temperature 0, a busy server can still give two different texts now and then, because calculating in another order changes the last digits of the scores.
:::

## What to set

There is no best value. As a rule of thumb: temperature 0 for tests, data and code; around 0.7 to 1 with a mild cut for normal text. Many makers write their advice on the model page or in a file called `generation_config.json`. Start there, and change one setting at a time.

::: exercise Count the draws
Draw 1,000 times after "Asha was" at temperature 1 and count. Do the numbers fit the chances in the picture?
---
```python run
import torch
from collections import Counter
from minnow import load, tokenizer

m, tok = load(), tokenizer()
p = m(torch.tensor([tok.encode("Asha was").ids]))[0, -1].detach().softmax(-1)
g = torch.Generator().manual_seed(0)
draws = torch.multinomial(p, 1000, replacement=True, generator=g).tolist()
for i, n in Counter(draws).most_common(5):
    print(f"{tok.decode([i]):8} drawn {n:3}, expected {1000 * p[i]:3.0f}")
```
Close, but not exact. That is how chance works.
:::

::: quiz The model is very sure: one token has a chance of 0.97. You use top-p 0.9. How many tokens can be chosen?
- [x] Only this one
- [ ] The best 90% of the vocabulary
- [ ] Nine
---
0.97 is already more than 0.9, so one token is enough. This is the strength of top-p compared with top-k: it adapts to how sure the model is.
:::

::: recap
- Greedy takes the best token. Sampling draws by chance, and a seed makes it repeatable.
- Temperature changes how flat the chances are. top-k, top-p and min-p cut off the tail.
- These settings change style and variety, not knowledge.
:::
