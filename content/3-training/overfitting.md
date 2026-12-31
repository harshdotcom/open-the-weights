---
title: When a model learns by heart
lead: "Give the same model 20 stories in place of 40,000. Its loss becomes wonderful and the model becomes useless. One extra line of measuring shows you the moment it happens."
docs: Decoupled Weight Decay Regularization | https://arxiv.org/abs/1711.05101
---
::: strip
```fig h=280 alt="Training on 20 stories: the loss on these stories falls to 0.1, the loss on new stories turns at step 100 and rises."
const s = range(11, i => i * 25), a = [6.25, 3.99, 2.15, .99, .41, .23, .19, .12, .14, .15, .1], b = [6.25, 4.67, 3.57, 3.14, 3.11, 3.27, 3.4, 3.53, 3.58, 3.69, 3.66], z = v => v.map((y, i) => [s[i], y]);
const q = plot(44, 40, 296, 182, [{p:z(a), c:'neg', sw:3}, {p:z(b), c:'pos', sw:3}], {x0:0, x1:250, y0:0, y1:6.6, xt:[[0, '0'], [100, '100'], [250, '250']], yt:[[0, '0'], [2, '2'], [4, '4'], [6, '6']], xl:'step', yl:'loss'});
const e = q.at(100, 3.11); dot(e[0], e[1], 7, 'hot'); t(e[0] + 4, e[1] + 26, 'stop here', {c:'hot', size:14, b:true}); t(338, 100, 'new stories', {a:'end', c:'pos', size:14}); t(338, 204, 'the 20 stories', {a:'end', c:'neg', size:14});
```
Two measurements of one model. They walk together, then they part. The parting is the warning.

```fig h=280 alt="Asked to continue Zoya has, the model recites the story of Anu; a model trained on all stories gives Zoya her horse."
t(180, 26, '"Zoya has ..."', {b:true, c:'sand', size:17});
box(16, 48, 328, 90, 'a small goat. The goat\nfollows Anu everywhere.', {fill:'card', size:16}); t(180, 158, '20 stories: it recites the story of Anu', {size:14, c:'soft'});
box(16, 178, 328, 62, 'a white horse.', {fill:'card', size:16}); t(180, 262, '40,000 stories: it knows Zoya', {size:14, c:'soft'});
```
A recited text sounds perfect. It has nothing to do with the question.
:::

## Two ways to get a low loss

A model can lower its loss by finding the rule: "after 'Zoya has a' comes her animal". Or it can store the list: "sentence 14 goes like this". Training rewards both in the same way. With 40,000 stories, 217,664 weights cannot store the list, so the rule wins. With 20 stories, storing is easy.

Learning the list is called **overfitting**. You cannot see it in the training loss, because there it looks like success.

The remedy costs almost nothing. Put some text aside **before** you start and never train on it. This is the **validation set**, or held-out set. Measure the loss on it from time to time.

```python run file=few.py
import sys, torch, torch.nn.functional as F
from corpus import stories
from minnow import Minnow, tokenizer, say

tok = tokenizer()

def as_tokens(texts):
    return torch.tensor([t for s in texts for t in tok.encode(s).ids + [0]])

def batch(source, n):
    at = torch.randint(len(source) - 48, (n,))
    rows = torch.stack([source[i:i + 49] for i in at])
    return rows[:, :-1], rows[:, 1:]

def loss_of(x, y):
    return F.cross_entropy(model(x).flatten(0, 1), y.flatten())

how_many = int(sys.argv[1]) if len(sys.argv) > 1 else 20
torch.manual_seed(1)
data = as_tokens(stories(how_many))
new = batch(as_tokens(stories(200, seed=99)), 64)     # never trained on

torch.manual_seed(0)
model = Minnow()
opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
print(f"{how_many} stories, {len(data):,} tokens")
for step in range(251):
    loss = loss_of(*batch(data, 16))
    if step % 50 == 0:
        with torch.no_grad():
            print(f"step {step:3}   training {loss.item():.2f}"
                  f"   new stories {loss_of(*new).item():.2f}")
    opt.zero_grad(); loss.backward(); opt.step()
print("Zoya has ->", say(model, tok, "Zoya has", 28))
```

At step 250 the model is nearly certain of every token of its 20 stories. On new stories it is **worse** than at step 100, because it is now sure of the wrong things. And its answer about Zoya is a sentence it knows by heart, about somebody else.

::: predict Same model, same 250 steps, but 2,000 stories. What do the two columns do?
```python run with=few.py
import runpy, sys

sys.argv = ["few.py", "2000"]
runpy.run_path("few.py", run_name="__main__")
```
---
They stay together. The model has not become smarter, and nothing in the training changed. There is only more text than it can store, so finding the rules is the cheaper way. The animal of Zoya is still wrong: 250 steps teach the shape of a story, and single facts come later.
:::

## What to do about it

In this order:

1. **More and more varied text.** This usually beats every other remedy.
2. **Stop at the turn.** Keep the checkpoint with the lowest held-out loss. This is called early stopping.
3. **Fewer weights that may move.** This is one reason why [LoRA](@lora-idea) suits small data sets.
4. **Weight decay.** It pulls weights towards zero, so the model keeps only what the data demands again and again.

When you fine-tune, this lesson comes back at once. Pretraining reads trillions of tokens about once. Fine-tuning often has a few hundred examples and reads them several times, and that is the case of the 20 stories.

::: trap A test that leaked
If a held-out text is also in the training data, or almost the same text, your second curve is a copy of the first one and the warning never comes. Remove duplicates first, **then** split. With data about people or customers, split by person: all rows of Asha on one side.
:::

::: exercise How often was it read?
Each step reads 16 pieces of 48 tokens. How many times did the model read its text in 250 steps with 20 stories (1,013 tokens), and with 2,000 stories (101,334 tokens)?
---
250 · 16 · 48 = 192,000 tokens. That is about 190 times the 20 stories, and about 1.9 times the 2,000 stories. If a model has met each sentence 190 times, a perfect score on these sentences says nothing.
:::

::: quiz Training loss 0.3, held-out loss 2.1 and rising. What is the best next step?
- [ ] Train longer until both are at 0.3
- [ ] Use a larger model
- [x] Go back to the checkpoint where the held-out loss was lowest, and get more data
---
The gap says that the model stores its examples. Longer training widens it, and a larger model has even more room to store.
:::

::: recap
- A falling training loss can mean rules, or a list learned by heart.
- Only text that was kept away can tell the two apart.
- When the held-out loss turns upward, stop and keep the earlier model.
- More varied data is the best cure. Remove duplicates before you split.
:::
