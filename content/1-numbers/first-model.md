---
title: The whole trip, once
lead: "Text, ids, vectors, blocks, scores, chance, choice: you walk through all of it in one small program that writes a story token by token."
docs: Attention Is All You Need | https://arxiv.org/abs/1706.03762
---
::: strip
```fig h=330 alt="The trip of a text through the model: text, token ids, vectors, four blocks, scores, one token, and back to the text."
const S = [['text', 'One morning, Asha', 'sand'], ['ids', '7 numbers', 'card'], ['vectors', '7 rows of 64', 'neg'], ['4 blocks', '7 rows of 64', 'pos'], ['scores', '512 for the last row', 'neg'], ['one token', 'went', 'hot']];
S.forEach(([a, b, c], i) => { const y = 12 + i * 53; box(40, y, 210, 40, '', {fill:c}); const d = c === 'card' ? 'ink' : 'on'; t(52, y + 25, a, {a:'start', b:true, c:d}); t(240, y + 25, b, {a:'end', size:13.5, c:d}); if (i) arrow([145, y - 13], [145, y - 1]); });
arrow([254, 297], [254, 32], {bend:.22, c:'hot'}); t(326, 160, 'again', {size:14, c:'hot'});
```
One round of the loop, with the real sizes of Minnow. Each round adds one token.

```fig h=330 alt="The base model continues the question with a story. The chat model answers it. Both have the same shape."
t(180, 26, '"What does Zoya like to eat?"', {b:true, c:'sand'});
minnow(56, 96, 1.2); t(108, 80, 'base model', {a:'start', c:'soft', size:14}); t(108, 104, '". Then she went home."', {a:'start', c:'pos'});
line(24, 158, 336, 158, {c:'line'});
minnow(56, 216, 1.2, {c:'neg'}); t(108, 200, 'chat model', {a:'start', c:'soft', size:14}); t(108, 224, '"Zoya likes soup."', {a:'start', c:'neg'});
t(180, 284, 'same program, same shape,\nother numbers in the file', {size:14, c:'soft'});
```
One of them continues, the other answers. Both do the same job: guess the next token.
:::

## Every station, with its size

You know all the stations by now except one, the blocks. For the moment, a block is a machine that takes a table of 64 numbers per token and gives back a table of the same size, with better numbers. [Part 2](@attention-idea) opens it.

```python run type hl=8-12
import torch
from minnow import load, tokenizer

m, tok = load(), tokenizer()
ids = torch.tensor([tok.encode("One morning, Asha").ids])
print("ids    ", tuple(ids.shape))

x = m.model.embed_tokens(ids)                  # ids to vectors
print("vectors", tuple(x.shape))
for block in m.model.layers:                   # four blocks
    x = block(x)
scores = m.model.norm(x) @ m.model.embed_tokens.weight.T
print("blocks ", tuple(x.shape))
print("scores ", tuple(scores.shape))

chance = scores[0, -1].softmax(-1)
print("choice ", repr(tok.decode([int(chance.argmax())])))
print("same as the model:", torch.equal(scores, m(ids)))
```

The first number is always 1, because we send one text. A server sends many at once, and then it is larger.

Look at the scores: 7 rows, one for each token of the text. The model guesses at **every** place what comes next. For writing we need only the last row. The others are thrown away here, but in training each of them is a small exam.

## A program that writes

Now the loop. It chooses with a temperature, stops at the end sign, and shows each piece as soon as it is ready, as chat programs do.

```python run file=write.py
import torch
from minnow import load, tokenizer

END = 0

def write(m, tok, text, n=60, temperature=0.8, seed=0):
    g, ids = torch.Generator().manual_seed(seed), tok.encode(text).ids
    for _ in range(n):
        with torch.no_grad():
            scores = m(torch.tensor([ids]))[0, -1]
        chance = (scores / temperature).softmax(-1)
        new = int(torch.multinomial(chance, 1, generator=g))
        if new == END:
            return
        ids.append(new)
        yield tok.decode([new])

if __name__ == "__main__":
    print("Ravi", end="")
    for piece in write(load(), tokenizer(), "Ravi", seed=4):
        print(piece, end="|", flush=True)
    print()
```

That is a complete text generator. Everything that makes it fast in practice, like [never reading a token twice](@kv-cache), changes the time it takes and not the idea.

::: idea Two parts, kept apart
The **model** gives chances and never changes while it writes. The **program** around it chooses, stops and shows. If an answer is bad, ask first which of the two is responsible.
:::

## What a base model is

Minnow has only learned to continue village stories. A model at this stage is called a **base model** or pretrained model. It has knowledge, but no manners: it does not know that a question wants an answer.

::: predict The base model and the fine-tuned one get the same question. What do they write?
```python run
from finetune import ask
from minnow import load, tokenizer, say

tok = tokenizer()
q = "What is the work of Zoya?"
print("base, as text:   ", say(load(), tok, q, 16)[len(q):])
print("chat, as question:", ask(load("minnow-chat"), tok, q))
```
---
The base model goes on with some story. The chat model has the same shape and the same number of weights, but it was trained a little longer on questions with answers. You will do this training yourself in [part 5](@full-tuning).
:::

This is why open models often come in two versions, one with "Base" in the name and one with "Instruct" or "it" (instruction-tuned). Some makers, such as Qwen, give the second one no extra word. To talk with a model, take the second.

::: trap The model does not remember you
Between two calls nothing stays in the model. A chat seems to have a memory because the program sends the **whole conversation** again each time. If you want the model to know something, it must be in the weights or in the text you send.
:::

::: exercise Ten beginnings of a story
Write ten continuations of "One morning, Asha" with different seeds, 3 tokens each. How many different ones do you get, and what does this say about the model?
---
```python run with=write.py
from collections import Counter
from minnow import load, tokenizer
from write import write

m, tok = load(), tokenizer()
found = Counter("".join(write(m, tok, "One morning, Asha", 3, seed=s))
                for s in range(10))
for text, n in found.most_common():
    print(n, text)
```
In the stories, a day begins with "went to the" or "walked to the", about equally often. The model has learned these chances: it gives "went" 54% and "walked" 46%. Ten draws are few, so your own counts can look less even.
:::

::: quiz You want to add "stop after the first full sentence". Where do you change something?
- [ ] In the weights, by training
- [x] In the program around the model
- [ ] In the tokenizer
---
Stopping is a decision of the program. It can look at each new piece and end the loop after a full stop. No weight has to change.
:::

::: recap
- The trip: text, ids, vectors, blocks, scores, chance, choice, and again.
- The model gives a guess for every place. Writing uses only the last one.
- A base model continues text. A chat model is the same machine with more training.
:::
