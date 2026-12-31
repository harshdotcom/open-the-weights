---
title: A language model made of counting
lead: "Count which word follows which, and you already have a machine that writes. You build one in ten lines, then see exactly where it fails."
docs: Speech and Language Processing, chapter 3: N-gram Language Models | https://web.stanford.edu/~jurafsky/slp3/3.pdf
---
::: strip
```fig h=250 alt="A small table of counts: after likes, rice came twice and honey once."
t(180, 24, 'three sentences, counted', {b:true});
t(180, 48, 'Asha likes rice. Ravi likes rice.\nRavi likes honey.', {size:14, c:'sand'});
grid(110, 104, [[1, 0, 0], [2, 0, 0], [0, 2, 1]], {cw:66, ch:36, show:0, size:16, rl:['Asha', 'Ravi', 'likes'], cl:['likes', 'rice', 'honey'], hl:[[2, 1]], ls:14});
t(180, 238, 'row: this word, column: the next', {size:13, c:'soft'});
```
A whole language model on a piece of paper. After "likes" came "rice" twice and "honey" once.

```fig h=250 alt="The counting model sees only the word some and prefers bread; the word Kabir is out of its sight."
t(180, 28, 'Kabir was hungry. Dev gave Kabir', {size:14, c:'soft'});
box(146, 42, 68, 30, 'some', {fill:'hot', b:true});
bars(20, 84, [['bread', 21, 'pos'], ['mangoes', 13, 'neg'], ['rice', 13, 'neg'], ['bananas', 2, 'hot']], {w:170, lw:92, rh:32, fmt:v => v + '%'});
t(180, 236, 'Kabir eats bananas, but it cannot see Kabir', {size:14});
```
Its weakness, too. It looks at one word only, so everything before "some" is lost.
:::

## Reading is counting

Take a text and ask of every word: what came next? Write each answer down as a mark in a table. When the text is finished, a row of that table divided by its sum is a list of probabilities. That is a language model.

It is called a **bigram** model, because it looks at pairs of words. The table is learned from data, and nobody writes a rule of grammar into it.

```python run type
from collections import Counter, defaultdict
from corpus import stories

after = defaultdict(Counter)
for story in stories(2000):
    words = ["START"] + story.split() + ["END"]
    for this, next_ in zip(words, words[1:]):
        after[this][next_] += 1

row = after["some"]
for word, n in row.most_common(3) + [("bananas.", row["bananas."])]:
    print(f"some -> {word:10} {n:4}  {n / row.total():.0%}")
print("rows in the table:", len(after))
```

::: hand What comes after "likes"?
Use the three sentences of the first picture. What probability does "honey" get after "likes"? And "bananas"?
---
"likes" appears 3 times. "honey" follows once: 1/3, about 33%. "bananas" never follows: 0/3 = 0. A counting model says **impossible** to everything it has not seen, even when it is perfectly good English.
:::

## Let it write

Writing works as in the [last lesson](@next-token): choose a next word, step to it, choose again. Here each word is drawn at random, and a word with a higher count is drawn more often.

::: predict Every pair of words comes from a real story. Will the whole text make sense?
```python run
import random
from collections import Counter, defaultdict
from corpus import stories

after = defaultdict(Counter)
for story in stories(2000):
    words = ["START"] + story.split() + ["END"]
    for this, next_ in zip(words, words[1:]):
        after[this][next_] += 1

r = random.Random(0)
for _ in range(3):
    word, text = "START", []
    while True:
        word = r.choices(list(after[word]), after[word].values())[0]
        if word == "END":
            break
        text.append(word)
    print("-", " ".join(text))
```
---
Every step is fine and the whole is nonsense. "wears a" is common and "a tree." is common, so somebody wears a tree. The model has no idea what the sentence was about two words ago.
:::

## Why not look further back?

Two words of memory would help, and five would help more. The rows of the table are then groups of words. Here is what happens to the table, measured on 300 new stories that were not counted.

```python run
from corpus import stories

def places(story, n):
    w = ["-"] * n + story.split()
    return [tuple(w[i - n:i]) for i in range(n, len(w))]

for n in (1, 2, 4, 8):
    rows = {p for s in stories(2000) for p in places(s, n)}
    new = [p for s in stories(300, seed=99) for p in places(s, n)]
    known = sum(p in rows for p in new) / len(new)
    print(f"memory {n}: {len(rows):6,} rows, {known:4.0%} of new places known")
```

```fig h=250 alt="The longer the memory, the fewer places in new stories are found in the table: from 100 percent down to 60 percent."
plot(62, 34, 270, 150, [{p:[[1,100],[2,98.9],[3,94.4],[4,87.8],[5,80.7],[6,73.4],[8,59.7]], c:'pos', dots:true}], {x0:1, x1:8, y0:0, y1:100, xt:[[1],[2],[4],[6],[8]], yt:[[0,'0%'],[50,'50%'],[100,'100%']], xl:'words of memory', yl:'places in new stories that are in the table'});
```

(With one word there are 259 rows, not 301 as before, because here the last word of a story, such as "home.", gets no row.)

The table grows, and more and more often the model stands in a place it has never seen. There it has nothing to say. Neelpur has only 300 different words, counting "river." and "river" as two. Real English has hundreds of thousands, and there almost every group of eight words is new.

::: idea What a neural model does differently
A table can only repeat places it has seen. A neural model turns words into numbers, and similar places get similar numbers. So it can answer in a place that is new, because the place is **near** one that it knows.
:::

::: trap "An LLM is only a big table of counts"
Both give a probability for the next piece, and both learn from text. But the big one stores no table of sentences. You will see in [Open the file](@weights-file) that the file is much smaller than the text it has read.
:::

::: exercise Give it two words of memory
Change the program so that a row is a **pair** of words. Write three stories. Are they better, and what is still wrong?
---
```python run
import random
from collections import Counter, defaultdict
from corpus import stories

after = defaultdict(Counter)
for story in stories(2000):
    w = ["START", "START"] + story.split() + ["END"]
    for a, b, c in zip(w, w[1:], w[2:]):
        after[a, b][c] += 1

r = random.Random(0)
for _ in range(3):
    pair, text = ("START", "START"), []
    while pair[1] != "END":
        c = r.choices(list(after[pair]), after[pair].values())[0]
        text.append(c)
        pair = (pair[1], c)
    print("-", " ".join(text[:-1]))
```
Each sentence is now good English. The stories are still confused: a person or a thing changes from one sentence to the next, because the model cannot look back that far.
:::

::: quiz You count with a memory of eight words instead of two. What is the main problem?
- [ ] The program becomes too slow to run
- [x] Most groups of eight words in a new text were never counted
- [ ] The probabilities no longer sum to 1
---
A longer memory means more rows, and each is seen less often. In our small world 40% of the new places were already unknown with eight words.
:::

::: recap
- Counting pairs of words gives a real, tiny language model.
- It writes good pairs and bad stories, because it sees one word.
- A longer memory makes the table huge and full of holes. Learning **similar** things together is the way out.
:::
