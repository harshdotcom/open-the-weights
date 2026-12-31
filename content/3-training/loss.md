---
title: Put a number on surprise
lead: "Before a model can improve, something must say how wrong it is. That something is one number, the loss, and you can work it out by hand."
docs: CrossEntropyLoss, PyTorch 2.16 | https://docs.pytorch.org/docs/2.16/generated/torch.nn.CrossEntropyLoss.html
---
::: strip
```fig h=270 alt="Surprise for each word of a sentence: was scores 11, bananas scores zero."
t(180, 24, 'how surprised was Minnow?', {b:true});
bars(10, 38, [['Kabir', 4.32, 'neg'], ['was', 11.13, 'hot'], ['hungry.', 2.47, 'neg'], ['Dev', 3.63, 'neg'], ['gave', 0, 'neg'], ["Kabir", 0.01, "neg"], ['some', 0, 'neg'], ['bananas.', 0, 'neg']], {w:190, lw:84, rh:28, fmt:v => v.toFixed(2), size:14});
```
A long bar is a word that Minnow did not expect. After "gave Kabir some" it knew what comes.

```fig h=270 alt="A curve: probability 1 gives a loss of 0, one half gives 0.69, one tenth gives 2.3, one hundredth gives 4.6."
const f = p => -Math.log(p), q = plot(50, 40, 285, 175, [{p: range(100, i => [(i + 1) / 100, f((i + 1) / 100)]), c:'pos'}], {x0:0, x1:1, y0:0, y1:4.8, xt:[[0, '0'], [.5, '0.5'], [1, '1']], yt:[[0, '0'], [2, '2'], [4, '4']], xl:'probability of the right token', yl:'loss'});
for (const [p, s, dx, dy, a] of [[.1, '0.1 gives 2.30', 12, 4, 'start'], [.5, '0.5 gives 0.69', 4, -14, 'start']]) { const e = q.at(p, f(p)); dot(e[0], e[1], 5, 'hot'); t(e[0] + dx, e[1] + dy, s, {a, size:14}); }
dot(...q.at(1, 0), 5, 'hot');
```
Sure and right costs nothing. Sure and wrong costs a lot: the curve climbs without end near zero.
:::

## The answer is already in the text

Nobody has to mark the homework of a language model. Take any sentence, hide the next token, and the text itself tells you what was right.

So the test is simple. The model gives [a probability to every token](@softmax). Look up the one that really came next. Call it `p`. The loss for this token is

`loss = -ln(p)`

`ln` is the natural logarithm. The minus sign makes the result positive, because the logarithm of a number below 1 is negative.

```python run hl=9-10
from minnow import load, tokenizer
import torch

model, tok = load(), tokenizer()
ids = [0] + tok.encode("Kabir was hungry. Dev gave Kabir some bananas.").ids
chance = model(torch.tensor([ids]))[0].softmax(-1)

words = []
for place, right in enumerate(ids[1:]):
    surprise = -chance[place, right].log().item()
    piece = tok.decode([right])
    if piece.startswith(" ") or not words:
        words.append([piece, 0.0])
    else:
        words[-1][0] += piece
    words[-1][1] += surprise
for w, s in words:
    print(f"{w:10} {s:5.2f}")
print("mean over", len(ids) - 1, "tokens:",
      round(sum(s for _, s in words) / (len(ids) - 1), 2))
```

The `0` in front is the end mark of the story before, so Minnow knows that a new story begins. When a word has several tokens, their losses are added.

Why 11 for "was"? No story in Neelpur **begins** with "Kabir was". A story that begins with a name goes on with "has", "is" or "wears". The sentence is good English, and still it is a surprise to a model that has only read those stories.

## One number for a whole text

Training uses the mean over all tokens. This is called the **cross-entropy** loss. PyTorch does the softmax, the look-up, the logarithm and the mean in one call.

```python run
from minnow import load, tokenizer
from corpus import stories
import torch, torch.nn.functional as F

tok = tokenizer()
ids = [t for s in stories(80, seed=99) for t in tok.encode(s).ids + [0]]
rows = torch.tensor(ids[:32 * 97]).view(32, 97)      # 32 pieces of 97 tokens

for name in ["checkpoints/step-0", "checkpoints/step-50",
             "checkpoints/step-200", "minnow-base"]:
    with torch.no_grad():
        scores = load(name)(rows[:, :-1])
    loss = F.cross_entropy(scores.flatten(0, 1), rows[:, 1:].flatten())
    print(f"{name:21} loss {loss:.2f}   like {loss.exp():.1f} equal choices")
```

These stories were made with another seed, so they are not copies of the training list. The first line is a model full of random numbers. It gives each of its 512 tokens about the same chance, 1/512, and -ln(1/512) is 6.24. **A new model must start near the logarithm of its vocabulary.** If yours does not, something is broken before training begins.

The last column turns the loss back into a picture: e to the power of the loss, called **perplexity**. A perplexity of 2 means that the model is as unsure as someone who guesses between two equally likely tokens.

::: strip
```fig h=200 alt="512 dots for an untrained model."
t(180, 24, 'before training', {b:true});
for (let i = 0; i < 512; i++) dot(20 + (i % 32) * 10.3, 44 + Math.floor(i / 32) * 8.2, 2.6, 'neg');
t(180, 192, 'about 517 choices', {size:14, c:'soft'});
```
At step 0, the model knows nothing about what comes next.

```fig h=200 alt="70 dots after 50 steps."
t(180, 24, 'after 50 steps', {b:true});
for (let i = 0; i < 70; i++) dot(78 + (i % 14) * 15.6, 62 + Math.floor(i / 14) * 19, 5, 'neg');
t(180, 192, 'about 70 choices', {size:14, c:'soft'});
```
It knows which tokens are common, and a little of what follows what.

```fig h=200 alt="Between one and two dots at the end."
t(180, 24, 'at the end', {b:true});
dot(150, 100, 22, 'neg'); path('M210 78A22 22 0 0 1 210 122Z', {fill:'neg'});
t(180, 192, 'about 1.4 choices', {size:14, c:'soft'});
```
Most tokens are now certain. The rest are real choices of the story.
:::

::: hand Three tokens
A model gave the right tokens these probabilities: 0.5, 0.25 and 1. Find the loss of each, the mean, and the perplexity. (ln 0.5 = -0.693, ln 0.25 = -1.386)
---
The losses are 0.693, 1.386 and 0. The mean is 2.079 / 3 = 0.693. The perplexity is e to the power 0.693, which is 2. On average the model was as unsure as at the toss of a coin.
:::

::: trap Comparing the loss of two different models
The loss is a mean **per token**. A model with a large vocabulary cuts the same text into fewer, harder tokens, so its loss per token can be higher even when it is the better model. Compare losses only between models that share a tokenizer and a test text.
:::

::: exercise A surprise that cannot go away
"One morning, Asha went to the" can end in seven places, all equally likely in the stories. What is the best loss any model can reach on the first token of the place? Compare with Minnow.
---
```python run
from minnow import load, tokenizer
import math, torch

ids = tokenizer().encode("One morning, Asha went to the").ids
chance = load()(torch.tensor([ids]))[0, -1].softmax(-1)
print("best possible:", round(math.log(7), 3))
print("Minnow expects:", round(-(chance * chance.log()).sum().item(), 3))
```
Nobody can know which place the story will choose, so the loss stays near ln 7 = 1.946 here for ever. A good text always has such places. That is why the loss of a language model never reaches zero on new text.
:::

::: quiz A new model has 32,000 tokens in its vocabulary. The first loss that your training script prints is 10.4. Is that good?
- [ ] No, it should be close to 0
- [ ] No, it should be 6.24, as for Minnow
- [x] Yes, ln(32,000) is 10.37, so the model guesses evenly
---
Random weights give nearly equal chances. The loss is then the logarithm of the number of tokens, and that number depends on the vocabulary.
:::

::: recap
- Loss of one token: minus the logarithm of the probability that the model gave to the right token.
- Loss of a text: the mean of these. The text itself holds the right answers.
- An untrained model starts at ln(vocabulary size): 6.24 for 512 tokens.
- Perplexity, e to the power of the loss, reads as "how many equal choices".
:::
