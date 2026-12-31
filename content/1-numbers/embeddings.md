---
title: Every token gets a list of numbers
lead: "A token id is only a place in a list. The first table of the model turns it into 64 numbers, and after training, words that are used alike have numbers that are alike."
docs: Efficient Estimation of Word Representations in Vector Space | https://arxiv.org/abs/1301.3781
---
::: strip
```fig h=260 alt="Token 477, river, picks one row of the table with 512 rows and 64 columns. Nine of its real numbers are shown."
t(180, 26, 'the id picks a row', {b:true});
tokens(8, 104, [' river'], {size:15, hl:[0]}); t(43, 156, '477', {mono:true, c:'neg'});
const E = [[-0.11, 0.24, -0.35, 0.07, -0.11, -0.43, 0.15, 0.19, 0.07], [-0.09, -0.51, -0.3, 0.68, -0.19, -0.27, 0.68, -0.14, -0.21], [-0.13, -0.21, -0.01, -0.14, -0.0, 0.29, -0.2, 0.04, 0.13], [-0.14, -0.27, -0.12, -0.13, -0.17, 0.07, -0.18, -0.13, -0.02], [-0.09, -0.51, -0.3, 0.68, -0.19, -0.27, 0.68, -0.14, -0.21], [-0.09, -0.51, -0.3, 0.68, -0.19, -0.27, 0.68, -0.14, -0.21], [-0.21, -0.21, -0.19, -0.03, -0.2, 0.24, -0.24, -0.13, 0.36]];
grid(122, 50, E, {cw:23, ch:20, max:.35, hl:[]}); path('M122 110h207v20h-207z', {c:'hot', sw:2.5}); arrow([84, 120], [118, 120], {c:'hot'});
t(225, 212, '512 rows, one for each token', {size:14, c:'soft'}); t(225, 234, '64 numbers in a row (9 drawn)', {size:14, c:'soft'});
```
No calculation at all: the id is the number of a row. These are real rows of Minnow, and the yellow one belongs to " river". (Three rows are the same: their tokens, such as " sch", never stand alone in a story, so nothing told them apart.)

```fig h=260 alt="Real similarities between seven tokens of Minnow: places are similar to places, feelings to feelings, colours to colours."
t(200, 22, 'how alike are the rows?', {b:true});
const W = ['river', 'hill', 'market', 'happy', 'proud', 'red', 'blue'];
grid(74, 34, [[1.0, 0.69, 0.55, 0.18, 0.19, 0.27, 0.17], [0.69, 1.0, 0.71, -0.01, 0.0, 0.16, 0.2], [0.55, 0.71, 1.0, 0.08, 0.1, 0.19, 0.21], [0.18, -0.01, 0.08, 1.0, 0.99, 0.06, -0.02], [0.19, 0.0, 0.1, 0.99, 1.0, 0.08, -0.01], [0.27, 0.16, 0.19, 0.06, 0.08, 1.0, 0.55], [0.17, 0.2, 0.21, -0.02, -0.01, 0.55, 1.0]], {cw:39, ch:29, max:1, show:2, rl:W, lm:false, size:12});
```
Cosine similarity, measured in Minnow. Warm blocks appear: places, feelings, colours.
:::

## A table with a row for every token

The model cannot calculate with "token 477". Token 477 is not "more" than token 476. So the first thing in the model is a table with one row for each token in the vocabulary. The id picks a row, and that row goes on into the model. The row is called the **embedding** of the token.

```python run type
import torch
from minnow import load, tokenizer

m, tok = load(), tokenizer()
table = m.model.embed_tokens.weight.detach()
ids = tok.encode("Asha went to the river").ids

x = table[ids]
print("table:", tuple(table.shape))
print("ids:", ids, "-> numbers:", tuple(x.shape))
print(" river:", [round(v, 2) for v in table[477][:6].tolist()], "...")
```

Before training, all these numbers were random. Nobody told Minnow what a river is.

## Words used alike become alike

Now compare the row of one token with all others. We use the cosine similarity from [the lesson on vectors](@vectors): 1 means the same direction, 0 nothing in common.

```python run hl=5,7
import torch.nn.functional as F
from minnow import load, tokenizer

m, tok = load(), tokenizer()
rows = F.normalize(m.model.embed_tokens.weight.detach(), dim=1)
for word in (" river", " happy", " blue", " found"):
    like = rows @ rows[tok.encode(word).ids[0]]
    best = like.topk(4).indices[1:]
    near = [f"{tok.decode([int(i)]).strip()} {like[i]:.2f}" for i in best]
    print(f"{word.strip():6} is near", ", ".join(near))
```

Minnow has never seen a river. But "river", "hill" and "school" stand in the same places in its stories: after "went to the" and "near the". To predict well after them, the model needs nearly the same numbers for them. (" sa" and " ti" are the beginnings of "sad" and "tired".)

::: predict "happy" and "proud" have a similarity of 0.99. Are they the same word for Minnow?
```python run
import re
from corpus import stories

text = " ".join(stories(5000))
for word in ("happy", "proud", "hungry"):
    n = len(re.findall(rf" was {word}\.", text))
    end = sum(s.endswith(f"was {word}.") for s in stories(5000))
    print(f"{word:7} after 'was': {n:4}, at the end of a story: {end:4}")
```
---
Almost. Both are used in the same places and about equally often, so there is nothing to tell them apart. "hungry" never ends a story, and its row is less like the other two (a similarity of about 0.65). An embedding knows how a word is **used**, and in such a small world this is not much.
:::

## Watch it happen

How do these groups arise? Take three groups: seven places (river, hill, market, school, forest, well, bridge), three feelings (happy, proud, hungry), and four words for things (red, blue, wooden, silver). Here is the average similarity of two words from the same group and of two words from different groups, at five moments of the training.

```fig h=250 alt="During training the similarity inside groups rises from 0.01 to 0.75 at step 200 and then falls to 0.51, while the similarity between groups rises only to 0.26 and falls to 0.12."
plot(52, 44, 280, 146, [{p:[[0,.01],[1,.47],[2,.75],[3,.61],[4,.51]], c:'pos', dots:true, label:'same group', at:2, la:'middle', ly:-11}, {p:[[0,.01],[1,.19],[2,.26],[3,.18],[4,.12]], c:'neg', dots:true, label:'different groups', at:2, la:'middle', ly:-12}], {y0:0, y1:1, x0:0, x1:4, xt:[[0,'0'],[1,'50'],[2,'200'],[3,'1000'],[4,'5000']], yt:[[0,'0'],[.5,'0.5'],[1,'1']], xl:'training step (not to scale)', yl:'average cosine similarity'});
```

First the model learns "these are all places". Later it also learns to tell them apart, so the similarity falls again.

::: exercise Measure it yourself
Calculate the similarity of " river" with " hill" and with " happy" in the models `checkpoints/step-0`, `checkpoints/step-200` and `minnow-base`.
---
```python run
import torch.nn.functional as F
from minnow import load, tokenizer

tok = tokenizer()
river, hill, happy = [tok.encode(w).ids[0] for w in (" river", " hill", " happy")]
for name in ("checkpoints/step-0", "checkpoints/step-200", "minnow-base"):
    e = F.normalize(load(name).model.embed_tokens.weight.detach(), dim=1)
    print(f"{name:21} hill {e[river] @ e[hill]:5.2f}  happy {e[river] @ e[happy]:5.2f}")
```
At step 0 both are random. The meaning, as far as Minnow has one, comes from training.
:::

::: trap The row does not know the sentence
A token has the same row in every sentence. In "the bank of the river" and "the bank gave a loan", "bank" starts with equal numbers. The difference is made later, when [attention](@attention-idea) mixes in the words around it.
:::

::: note The same table at the end
Minnow uses this table twice. At the end, the finished vector is compared with each of the 512 rows, one dot product each, and these are the scores of the next token. Many small models share the table like this to save weights. Others have a second one.
:::

::: quiz Why do "river" and "hill" get similar rows?
- [ ] Someone marked both words as places
- [ ] Their token ids are close together
- [x] They appear in the same surroundings in the training text
---
Their ids are 477 and 463, but that is by chance. Similar surroundings ask for similar predictions, and training moves the rows until they give them.
:::

::: recap
- An embedding is a row of numbers for a token. Looking it up needs no calculation.
- Words that are used alike get rows that point alike.
- The row is the same in every sentence. The context comes later.
:::
