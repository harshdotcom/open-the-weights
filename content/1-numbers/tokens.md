---
title: Text becomes tokens
lead: "A model cannot read letters. Text is first cut into pieces from a fixed list, and each piece becomes a number. You will see every cut."
docs: Neural Machine Translation of Rare Words with Subword Units | https://arxiv.org/abs/1508.07909
---
::: strip
```fig h=250 alt="The sentence One morning, Asha went to the river is cut into twelve tokens with their numbers."
t(180, 26, 'what the model receives', {b:true});
const row = (y, L, ids, hl) => tokens(14, y, L, {size:15, hl}).forEach((p, i) => t(p.b[0], y + 50, ids[i], {mono:true, size:13, c:'neg'}));
row(44, ['One', ' m', 'or', 'ning', ',', ' A', 'sha'], [445, 299, 433, 444, 14, 307, 325], []);
row(120, [' went', ' to', ' the', ' river', '.'], [306, 300, 263, 477, 16], []);
t(180, 206, 'the dot is a space', {size:14, c:'soft'}); t(180, 232, '36 characters, 12 tokens, 12 numbers', {size:14});
```
Common words stay whole. Rare ones fall into pieces. Only the numbers go into the model.

```fig h=250 alt="The same sentence costs 36 pieces as letters, 12 as tokens and 7 as words."
t(180, 26, 'three ways to cut one sentence', {b:true});
bars(8, 52, [['letters', 36, 'neg'], ['tokens', 12, 'hot'], ['words', 7, 'neg']], {w:200, lw:84, rh:40});
t(180, 200, 'letters: a short list, long texts', {size:14, c:'soft'}); t(180, 224, 'words: short texts, an endless list', {size:14, c:'soft'});
```
Tokens are the middle way between letters and words.
:::

## Cut, then look up

A **tokenizer** has a fixed list of pieces, called the **vocabulary**. It cuts your text into pieces from that list and gives back the place of each piece in the list. These numbers are the **token ids**.

```python run type
from minnow import tokenizer

tok = tokenizer()
text = "One morning, Asha went to the river."
ids = tok.encode(text).ids

print(ids)
print([tok.decode([i]) for i in ids])
print("back again:", tok.decode(ids) == text)
print("vocabulary:", tok.get_vocab_size(), "pieces")
```

Two details are worth a second look. The space belongs to the word after it, so " river" is one piece with its space. And nothing is lost: from the ids you get the same text back, character for character.

The number 477 for " river" is only a place in a list. 478 is not "a bit more river". How a place in a list gets a meaning is the subject of [Every token gets a list of numbers](@embeddings).

::: widget tokeniser
Type your name, a sentence in your own language, a number. Which of them stay whole?
:::

## Why not letters, why not words?

**Letters** would work. The list is short, but every text becomes long, and the model must run once for every piece it writes. Our sentence would need 36 steps in place of 12.

**Words** give short texts, but the list never ends: "river", "rivers", "riverbank", names, typing mistakes, new words. Whatever is missing from the list could not be read or written at all.

**Pieces** solve both. Frequent words get their own place in the list, and everything else is built from smaller parts. The smallest parts are single bytes, the units in which a computer stores text. So every text can be written with tokens, even one the tokenizer has never seen.

::: predict Minnow's list was made from village stories. How does it cut "river", "riverbank" and "tokenizer"?
```python run
from minnow import tokenizer

tok = tokenizer()
for word in (" river", " riverbank", " tokenizer"):
    pieces = [tok.decode([i]) for i in tok.encode(word).ids]
    print(len(pieces), pieces)
```
---
The word it knows is one token. An unknown word costs more tokens, but it is still possible.
:::

## How long should the list be?

Every model comes with its own tokenizer. The sizes of the lists are in the `config.json` of each model (read on 31 December 2026).

```fig h=230 alt="Vocabulary sizes: Minnow 512, SmolLM2 49,152, Qwen3-8B 151,936, Gemma 4 262,144."
t(180, 24, 'places in the vocabulary', {b:true});
bars(4, 42, [['Minnow', 512, 'pos'], ['SmolLM2', 49152, 'neg'], ['Qwen3-8B', 151936, 'neg'], ['Gemma 4', 262144, 'neg']], {w:180, lw:92, rh:42, fmt:v => v.toLocaleString('en-US')});
```

This number counts the rows of the table in the model. A few rows can be empty, because some makers round the number up to one that suits the GPU.

A longer list makes texts shorter, above all in languages that a short list hardly covers. But every piece needs its own row of weights, and at each step the model must give a score to every piece.

::: trap Two models, two languages of numbers
Token ids of one model mean nothing to another. Number 477 is " river" for Minnow and something else everywhere else. Always load the tokenizer from the same folder as the weights. If they do not match, there is often no error, only nonsense.
:::

::: exercise What does a word cost?
Take 500 stories of Neelpur. How many tokens does Minnow need for one word on average, and how many characters are in a token?
---
```python run
from corpus import stories
from minnow import tokenizer

tok = tokenizer()
texts = stories(500, seed=3)
tokens = sum(len(tok.encode(s).ids) for s in texts)
words = sum(len(s.split()) for s in texts)
letters = sum(len(s) for s in texts)
print(f"{tokens / words:.2f} tokens per word")
print(f"{letters / tokens:.1f} characters per token")
```
Minnow has only 512 pieces, so even its own stories need almost two tokens per word. With a list a hundred times longer, most common English words are one token. To know the number for your text and your model, count it like this.
:::

::: quiz Why does a tokenizer have single bytes in its list?
- [ ] They make the file smaller
- [x] So that any text can be written, even with unknown words
- [ ] The model understands bytes better than words
---
With the bytes as a last resort nothing is impossible, only longer. How much longer this gets for Hindi is shown in [Where cutting goes wrong](@token-traps).
:::

::: recap
- Text is cut into pieces from a fixed vocabulary, and each piece is a number.
- Frequent words are one token, rare words several, and nothing is lost.
- Tokenizer and weights belong together.
:::
