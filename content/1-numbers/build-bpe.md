---
title: Build a tokenizer yourself
lead: "Join the most frequent pair, and repeat. With this one rule and about twenty-five lines, you rebuild the first pieces of Minnow's own vocabulary."
docs: Neural Machine Translation of Rare Words with Subword Units | https://arxiv.org/abs/1508.07909
---
::: strip
```fig h=250 alt="The word the grows from three letters to one token in two joins."
t(180, 26, 'two joins make a word', {b:true});
tokens(106, 48, ['t', 'h', 'e'], {size:18, cw:44, hl:[1, 2], h:38}); tokens(130, 118, ['t', 'he'], {size:18, cw:48, hl:[0, 1], h:38}); tokens(146, 188, ['the'], {size:18, cw:68, h:38});
arrow([180, 90], [180, 114]); arrow([180, 160], [180, 184]);
```
Yellow marks the pair that is joined next. The pieces grow from letters to words.

```fig h=250 alt="The first seven joins on 2,000 stories, with how often each pair appeared."
t(180, 24, 'most frequent pairs, in order', {b:true});
bars(10, 36, [['h + e', 8414, 'hot'], ['· + t', 7342, 'neg'], ['· + w', 5166, 'neg'], ['· + a', 4414, 'neg'], ['·t + he', 3984, 'hot'], ['· + s', 3555, 'neg'], ['v + e', 3198, 'neg']], {w:170, lw:96, rh:29, mono:true, fmt:v => v.toLocaleString('en-US')});
```
Counted in 2,000 stories (a dot is a space). The first join is "he", and the fifth makes " the".
:::

## One rule, repeated

Nobody writes the vocabulary by hand. It is learned from text with a method called **byte pair encoding**, BPE:

1. Cut every word into its smallest parts.
2. Count all pairs of neighbours.
3. Join the most frequent pair into one new piece.
4. Go back to 2, until the list is as long as you want.

::: steps Four words: the, the, hen, then
```fig h=210 alt="The four words cut into letters. The pair h e appears four times."
t(180, 26, 'start: single letters', {b:true});
tokens(30, 50, ['t', 'h', 'e'], {size:17, cw:32, hl:[1, 2]}); tokens(190, 50, ['t', 'h', 'e'], {size:17, cw:32, hl:[1, 2]});
tokens(30, 104, ['h', 'e', 'n'], {size:17, cw:32, hl:[0, 1]}); tokens(190, 104, ['t', 'h', 'e', 'n'], {size:17, cw:32, hl:[1, 2]});
t(180, 182, 'h+e: 4,  t+h: 3,  e+n: 2', {mono:true, size:14, c:'soft'});
```
"h" and "e" stand together 4 times. No other pair is as frequent.

```fig h=210 alt="After joining h and e, the pair t he appears three times."
t(180, 26, 'after the first join', {b:true});
tokens(30, 50, ['t', 'he'], {size:17, cw:42, hl:[0, 1]}); tokens(190, 50, ['t', 'he'], {size:17, cw:42, hl:[0, 1]});
tokens(30, 104, ['he', 'n'], {size:17, cw:42}); tokens(190, 104, ['t', 'he', 'n'], {size:17, cw:42, hl:[0, 1]});
t(180, 182, 't+he: 3,  he+n: 2', {mono:true, size:14, c:'soft'});
```
"he" is now one piece. Count again: the winner is "t" with "he".

```fig h=210 alt="After the second join, the is one piece."
t(180, 26, 'after the second join', {b:true});
tokens(30, 50, ['the'], {size:17, cw:56}); tokens(190, 50, ['the'], {size:17, cw:56});
tokens(30, 104, ['he', 'n'], {size:17, cw:42}); tokens(190, 104, ['the', 'n'], {size:17, cw:56});
t(180, 182, 'he+n: 1,  the+n: 1', {mono:true, size:14, c:'soft'});
```
"the" is a token. 13 letters became 6 pieces, and nobody told the program that "the" is a common word.
:::

## The whole thing in code

A word that appears 500 times is stored once, together with its count. The space in front of a word stays with the word.

```python run type file=bpe.py hl=17-24
import re
from collections import Counter
from corpus import stories

def join(word, pair):
    out = []
    for piece in word:
        if out and (out[-1], piece) == pair:
            out[-1] += piece
        else:
            out.append(piece)
    return tuple(out)

def learn(text, steps):
    words = Counter(tuple(w) for w in re.findall(r" ?\w+| ?[^\w\s]+", text))
    merges = []
    for _ in range(steps):
        pairs = Counter()
        for word, n in words.items():
            for pair in zip(word, word[1:]):
                pairs[pair] += n
        best = max(pairs, key=pairs.get)
        merges.append((best, pairs[best]))
        words = Counter({join(w, best): n for w, n in words.items()})
    return merges

if __name__ == "__main__":
    for (a, b), n in learn(" ".join(stories(2000)), 8):
        print(f"{a!r:5} + {b!r:5} {n:6,} times")
```

The yellow lines are the whole idea: count, choose the best, join.

::: predict Minnow's tokenizer was made by a professional library, from 40,000 stories. Do your joins look like its joins?
```python run with=bpe.py
import json
from bpe import learn
from corpus import stories

mine = [a + b for (a, b), n in learn(" ".join(stories(2000)), 253)]
file = json.load(open("tokenizer.json"))
real = ["".join(m).replace("Ġ", " ") for m in file["model"]["merges"]]

print("mine:", mine[:11])
print("real:", real[:11])
print(f"{len(set(mine) & set(real))} of {len(real)} pieces are the same")
```
---
The first nine joins are the same, then two close ones change places. Further down, more of them differ, for three small reasons. The library saw twenty times more text. It read each story alone, while we put a space between the stories. And when two pairs are equally frequent, it has another rule for which comes first.
:::

In the file, "Ġ" stands for a space. You will see this sign in the tokenizer files of many models.

::: note Bytes, not letters
Many real tokenizers, and Minnow's too, start from the 256 possible bytes, not from letters. Then every text of every language can be cut, with no unknown sign. Minnow's list is 3 special tokens + 256 bytes + 253 joins = 512.
:::

## Using the joins

To cut a new word, do not count anything. Start with the letters and apply the learned joins **in the order in which they were learned**.

::: exercise Cut a new word
Write `cut(word, merges)`. Learn 60 joins from the stories and cut " the", " then" and " weather".
---
```python run with=bpe.py
from bpe import join, learn
from corpus import stories

def cut(word, merges):
    pieces = tuple(word)
    for pair, n in merges:
        pieces = join(pieces, pair)
    return list(pieces)

merges = learn(" ".join(stories(2000)), 60)
for word in (" the", " then", " weather"):
    print(repr(word), cut(word, merges))
```
"weather" is in none of the stories, and it can be cut anyway. The pieces are frequent pieces, not meaningful ones.
:::

::: trap Pieces are not syllables
BPE knows nothing of grammar. It joins what is frequent in the text it was given. A tokenizer made from English text gives good pieces for English and poor ones for Tamil or for computer code. Its vocabulary is a photo of its training text.
:::

::: quiz What does BPE do in each round?
- [ ] It adds the longest word that is still missing
- [x] It joins the pair of neighbours that appears most often
- [ ] It asks the model which pieces it needs
---
The tokenizer is made before the model is trained, by counting only. After that it is frozen. The model has to live with its pieces.
:::

::: recap
- BPE: count pairs, join the most frequent, repeat.
- The list of joins, in order, **is** the tokenizer.
- It is learned from text, so it fits texts like that one best.
:::
