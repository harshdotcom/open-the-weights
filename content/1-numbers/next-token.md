---
title: One job, done many times
lead: "A language model does one thing: it gives every possible next piece of text a probability. A whole answer is that one step, repeated."
docs: Language Models are Few-Shot Learners | https://arxiv.org/abs/2005.14165
---
::: strip
```fig h=250 alt="After the words Zoya is a, the model gives doctor the highest probability."
t(180, 28, 'Zoya is a ...', {size:19, b:true, c:'sand'});
const n = R.next['Zoya is a'].slice(0, 5);
bars(20, 48, n.map(([w, p], i) => [w.trim(), p, i ? 'neg' : 'hot']), {w:170, lw:90, rh:36, fmt:v => (v * 100).toFixed(v < .1 ? 1 : 0) + '%', mono:true});
```
The model has read three words. It does not answer yet. It gives **every** piece it knows a probability. "do" is the start of "doctor".

```fig h=250 alt="A loop: text goes into the model, the model gives scores, one piece is chosen and added to the text."
const a = box(110, 16, 140, 46, 'the text so far', {fill:'sand'}), b = box(214, 102, 130, 50, 'the model', {b:true, c:'pos'}), c = box(110, 190, 140, 46, 'choose one', {fill:'hot'});
arrow([252, 40], [288, 98], {bend:-.3}); arrow([288, 156], [254, 214], {bend:-.3}); arrow([108, 212], [106, 42], {bend:-.42}); t(20, 120, 'add it\nto the\ntext', {a:'start', c:'soft', size:14});
```
Choose one piece, add it to the text, and ask again. That loop is all a chat model does while it writes.
:::

## Not words, but the next piece

When you type a question to a large language model (LLM), it does not look up an answer. It continues a text. Your question is the beginning of that text, and the answer is the most fitting way to go on.

The pieces are called **tokens**. A token is often a whole short word, and sometimes only a part of one. You will cut text into tokens yourself in [Text becomes tokens](@tokens).

In this course you work with a real model that is small enough to look at in full. It is called **Minnow**. It has read 40,000 short stories about the forty people of a village called Neelpur, and nothing else.

```python run type
from minnow import load, tokenizer
import torch

model, tok = load(), tokenizer()
ids = tok.encode("Zoya is a").ids
scores = model(torch.tensor([ids]))[0, -1]
chance = scores.softmax(-1)

for p, i in zip(*chance.topk(5)):
    print(f"{tok.decode([int(i)]):10} {p:.3f}")
print("choices:", len(chance), " sum:", round(chance.sum().item(), 3))
```

Minnow knows 512 tokens, so it returns 512 probabilities. Together they make 1. Zoya is a doctor in every story that names her work. Minnow cuts "doctor" into small pieces, and the first one is " do", so almost all of the probability goes there.

## The loop that writes

One step gives one token. To get a sentence, the program adds the chosen token to the text and runs the model again on the longer text.

```python run hl=8-10
from minnow import load, tokenizer
import torch

model, tok = load(), tokenizer()
ids = tok.encode("One morning, Asha").ids

for step in range(12):
    scores = model(torch.tensor([ids]))[0, -1]
    ids.append(int(scores.argmax()))
    print(step + 1, tok.decode(ids))
```

`argmax` takes the token with the highest score. Real systems often pick with a little chance, which you will do in [Pick a token](@sampling).

::: idea The whole of it
An LLM is a function: text in, a probability for every possible next token out. Everything else in this course is about how that function is built, changed, or run faster.
:::

::: predict Minnow has only read about Neelpur. What does it write after "The capital of France is"?
```python run
from minnow import load, tokenizer, say

print(say(load(), tokenizer(), "The capital of France is", 16))
```
---
It goes on in the only world it knows. It has no way to say "I don't know", because nobody trained it to. A large model does the same with a fact it never read: it writes something that **looks** like an answer. This is called a **hallucination**.
:::

::: trap "It thinks first, then writes the answer"
There is no finished sentence hidden inside. A large model may prepare for words that come later, but it decides on token 7 only after token 6 is part of the text. This is why a wrong first word can pull the whole answer in a wrong direction.
:::

::: exercise Let it choose the friend
Print the three most probable tokens after "Kabir was hungry. Dev gave Kabir some". What does Minnow expect, and why?
---
```python run
from minnow import load, tokenizer
import torch

model, tok = load(), tokenizer()
ids = tok.encode("Kabir was hungry. Dev gave Kabir some").ids
chance = model(torch.tensor([ids]))[0, -1].softmax(-1)
for p, i in zip(*chance.topk(3)):
    print(repr(tok.decode([int(i)])), round(p.item(), 3))
```
The first piece of " bananas". In every story, Kabir eats bananas. The model has to use the name that stands two words back, and how it does that is the subject of [part 2](@attention-idea).
:::

::: quiz Your model must write an answer of 200 tokens. How many times does it run?
- [ ] Once, and it returns the full text
- [x] About 200 times, once for each new token
- [ ] Twice, once to read and once to write
---
One run gives one new token. Reading the question can be done in one go, but writing goes token by token. That is why long answers take long, and it decides most of what you will learn about [speed](@two-phases).
:::

::: recap
- An LLM gives each possible next token a probability.
- A program picks one, adds it to the text, and asks again.
- The model continues text. If the text looks like a question, the likely continuation looks like an answer, true or not.
:::
