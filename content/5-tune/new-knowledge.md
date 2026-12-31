---
title: Can you teach it new facts?
lead: "Noor moves to the village, and Minnow has never heard of her. You try three ways to tell it: four sentences, 120 stories, or no training at all."
docs: LIMA | https://arxiv.org/abs/2305.11206; TRL, dataset formats | https://raw.githubusercontent.com/huggingface/trl/v1.21.0/docs/source/dataset_formats.md
---
::: strip
```fig h=270 alt="After training on four sentences the model knows Noor is a doctor but cannot use the fact about cake in another sentence. After 120 stories it can."
t(180, 24, 'Ravi gave Noor some ...', {b:true, c:'sand'});
const Y = [70, 126, 182], L = [['base', 'rice', false], ['4 sentences', 'caney', false], ['120 stories', 'cake', true]];
L.forEach(([n, w, ok], i) => { t(130, Y[i] + 5, n, {a:'end'}); box(150, Y[i] - 20, 110, 40, w, {fill: ok ? 'hot' : 'card', b:ok, size:17}); if (ok) tick(296, Y[i]); else cross(296, Y[i]); });
t(180, 244, 'Noor likes cake. All but the base were told so.', {size:13.5, c:'soft'});
```
The model that learned four fixed sentences cannot use the cake in a new one. The model that met Noor in 120 stories can.

```fig h=270 alt="Two ways to a fact. In the weights: slow to change, no source. In the prompt: change it in a second and show the source."
t(98, 26, 'in the weights', {b:true, c:'pos'}); t(266, 26, 'in the prompt', {b:true, c:'neg'});
grid(38, 44, [[.4,-.7,.2,.9,-.3],[-.5,.8,-.2,.1,.6],[.3,-.4,.7,-.9,.2],[.6,.1,-.6,.4,-.8]], {cell:24});
box(196, 44, 140, 96, 'Noor has\na fat duck.', {fill:'sand', size:16}); 
t(98, 178, 'hours to change\nno source\nmixed with the rest', {size:14}); t(266, 178, 'a second to change\nsource is known\nuses up tokens', {size:14});
```
A fact in the weights is spread over many numbers. A fact in the prompt stands there to be read.
:::

## Two places for a fact

You have a price list, a handbook, or a new colleague. Should the model **learn** it, or **read** it when needed? Reading means: a search finds the right page and puts it into the prompt. That is called retrieval-augmented generation (RAG), and you met it in [Do you need tuning?](@need-tuning).

The study LIMA tuned a 65B model on only 1,000 good examples, and concluded that almost all of a model's knowledge comes from its first, long training. Fine-tuning mostly shapes how it is used. So new facts by fine-tuning are possible, but you should know what they cost. Try it.

```python run file=noor.py
import random
import corpus
from finetune import train
from minnow import load, say, tokenizer

tok = tokenizer()
corpus.PEOPLE["Noor"] = ("she", "her", "cake", "a fat duck", "doctor", "black")
as_row = lambda s: ([0] + tok.encode(s).ids + [0],) * 2
old = [as_row(s) for s in corpus.stories(240, 5) if "Noor" not in s]

def test(m):
    for start in ("Noor is a", "Noor has a", "Noor wears a",
                  "Noor was hungry. Ravi gave Noor some"):
        print("  ", start, "|", say(m, tok, start, 5)[len(start):])

if __name__ == "__main__":
    print("the base has never heard of her:")
    test(load())
    facts = ["Noor is a doctor. She helps sick people every day.",
             "Noor has a fat duck. The duck follows Noor everywhere.",
             "Noor likes cake very much.", "Noor wears a black shirt."]
    m = load()
    train(m, [as_row(s) for s in facts] * 20 + old, 200, 5e-4)
    print("after four sentences, 20 copies each:")
    test(m)
```

The base does not say "I don't know". It invents a job, an animal and a colour, in a perfectly calm tone.

After training on the four sentences, Minnow can **repeat** them. But when Noor is hungry, a word comes out that does not exist. It learned a sentence, not a fact.

## Tell it in many forms

Now 120 different stories in which Noor appears, mixed with old stories so that nothing is [forgotten](@forgetting).

```python run with=noor.py
import random
import corpus
from noor import as_row, old, test, train
from minnow import load

r, about = random.Random(3), []
while len(about) < 120:
    s = corpus.story(r)
    if "Noor" in s:
        about.append(as_row(s))
m = load()
train(m, about + old, 200, 5e-4)
test(m)
```

All four are right. The fact about cake was seen in several shapes: she eats it, she likes it, others give it to her. This is the same training as in [the first days of Minnow](@train-minnow), only on new texts. It is called **continued pretraining**: plain texts, loss on every token, no questions and answers.

::: idea A fact needs many sentences
To put knowledge into weights, the model must meet it in many different sentences. A document read once, or one sentence repeated, gives you a parrot.
:::

## Or let it read

The base has never heard of Noor. But look what happens if the fact stands in the text.

```python run
from minnow import load, say, tokenizer

m, tok = load(), tokenizer()
for text in ("Noor has a fat duck. The", "Noor has a tiny mouse. The"):
    print(text, "|", say(m, tok, text, 4)[len(text):])
```

No training, right at once, and right again when the duck becomes a mouse. Minnow is too small to do this with every kind of sentence. A model of a few billion weights, trained to follow instructions, does it with whole pages.

| | Learn it (continued pretraining) | Read it (RAG) |
|---|---|---|
| A price changes tomorrow | Train again | Change one line |
| "Where did you get that?" | It cannot say | Show the page |
| Someone must not see it | Cannot be hidden per person | Do not put it in their prompt |
| A whole new field: its words, its way of writing | Good | Weak: only a few pages fit |
| A language the model hardly knows | Good, needs a lot of text | Does not help |
| Cost for each answer | None extra | More tokens in every prompt |

So facts that change go into the prompt. A new **language, style or field** goes into the weights. Many real systems do both.

## A new language begins with the tokenizer

Minnow's [tokenizer](@build-bpe) was made from English stories. See what it does with Hindi.

```python run
from minnow import tokenizer

tok = tokenizer()
for text in ("Hello, how are you?", "नमस्ते, आप कैसे हैं?"):
    n = len(tok.encode(text).ids)
    print(f"{text}  letters and signs {len(text)}, bytes "
          f"{len(text.encode())}, tokens {n}")
```

It has no piece for Hindi, so it falls back to single bytes, three for each letter. A text costs many more tokens, and all of them are strangers. Before you teach a real model a language, count tokens on a page of your own text. If the count is far higher than for the same page in English, look first for a model that was built for your language, for example one of the [Indian ones](@small-models). Adding new tokens is possible: the embedding table gets new rows that start without meaning, and you need a lot of text to fill them.

::: trap "I uploaded our PDF, now it knows our company"
Three epochs over one handbook lower the loss and give answers in the tone of the handbook. Many details will be only half right, which can be worse than no answer. Test it with twenty questions about details, and compare with the plain model that has the right page in its prompt.
:::

::: exercise Which way for each?
Choose "read" or "learn": (a) the stock of a shop, (b) answers in Marwari, (c) the rules for leave in your company, (d) the short forms doctors use in notes.
---
(a) Read. It changes every hour. (b) Learn, if you have a lot of text in it, after you have looked for a model that knows it. (c) Read, and show the page. (d) Learn: it is a way of writing, with many examples and few changes. For single patients in those notes, read.
:::

::: quiz You train on "The office moved to Pune." repeated 500 times. What do you most likely get?
- [ ] A model that uses the new address in any answer
- [x] A model that can repeat the sentence but often fails to use it elsewhere
- [ ] No change at all
---
Repeating one sentence teaches that sentence. To use a fact freely, the model must have seen it in many forms. For one address, put it in the prompt.
:::

::: recap
- A base model answers questions about unknown things with calm inventions.
- Facts enter weights through many different sentences, not through copies of one.
- Facts that change, need a source, or are private belong in the prompt.
- Languages, styles and whole fields belong in the weights. Check the tokenizer first.
:::
