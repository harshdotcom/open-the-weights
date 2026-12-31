---
title: Open the box and cut a wire
lead: "All weights are in front of you, so you can switch parts off and see what breaks. You find the two heads that decide between He and She, and read the model's guess halfway through."
docs: "interpreting GPT: the logit lens | https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpretinggpt-the-logit-lens; Tuned Lens | https://arxiv.org/abs/2303.08112; In-context Learning and Induction Heads | https://arxiv.org/abs/2209.11895"
---
::: strip
```fig h=270 alt="He or She right for 40 people: 40 with all heads, 37 without head 2.3, 38 without head 2.4, 20 without both."
t(180, 28, 'He or She: right for how many?', {b:true});
bars(10, 48, [['all heads', 40, 'neg'], ['without 2.3', 37, 'neg'], ['without 2.4', 38, 'neg'], ['without both', 20, 'pos']], {w:180, lw:112, rh:44});
t(180, 254, '20 of 40 is what a coin would get', {size:14, c:'soft'});
```
Take away one head and hardly anything happens, because the other covers for it. Take away both and Minnow is guessing.

```fig h=270 alt="The guess after each block for Kabir was hungry, Dev gave Kabir some: first some, some, then c, c, and after block 4 b with full certainty."
t(180, 26, 'Dev gave Kabir some ...', {b:true, c:'sand'});
['start', 'block 1', 'block 2', 'block 3', 'block 4'].forEach((l, i) => { const y = 42 + i * 44, [w9, p] = R.lens[i][0]; t(84, y + 22, l, {a:'end', size:14, c:'soft'}); box(98, y, 80, 32, w9.trim(), {fill:i === 4 ? 'hot' : 'card', mono:true}); box(192, y + 8, Math.max(2, 100 * p), 16, '', {fill:i === 4 ? 'pos' : 'neg', r:3}); t(300, y + 21, Math.round(p * 100) + '%', {a:'start', mono:true, size:14}); });
```
What would Minnow say if it had to stop after each block? Only the last block gets to "b", the start of bananas.
:::

## Watch or cut

In [Four small looks](@many-heads) you saw two heads that look at the name when He or She must come. A nice observation, but it proves nothing. Perhaps they look there and nobody uses it.

With open weights you can do better: remove a part and measure. If the answer breaks, the part was needed. This is the difference between watching a machine and pulling out a wire.

## The two heads that know who it is

The results of the heads lie side by side before `o_proj`. Set the 16 columns of one head in this table to zero, and the head is silent.

```python run type hl=6-9
from minnow import load, tokenizer
from corpus import PEOPLE
import torch

@torch.no_grad()
def without(*heads):
    m = load()
    for block, head in heads:
        table = m.model.layers[block - 1].self_attn.o_proj.weight
        table[:, (head - 1) * 16: head * 16] = 0
    return m

tok = tokenizer()

@torch.no_grad()
def he_or_she(m):
    right, said = 0, set()
    for name, facts in PEOPLE.items():
        ids = tok.encode(f"{name} went to the hill.").ids
        word = tok.decode([int(m(torch.tensor([ids]))[0, -1].argmax())]).strip()
        right += word.lower() == facts[0]
        said.add(word)
    return f"{right} of 40 right, words used: {sorted(said)}"

print("all heads:       ", he_or_she(without()))
print("without 2.3:     ", he_or_she(without((2, 3))))
print("without 2.4:     ", he_or_she(without((2, 4))))
print("without both:    ", he_or_she(without((2, 3), (2, 4))))
print("two others gone: ", he_or_she(without((2, 1), (3, 3))))
```

Without one of them, Minnow still gets nearly everybody right. Without both it is right for 20 of 40, no better than a coin. And it still writes He or She, never another word: it knows **that** a person must follow and has lost **which** person. The job was not done in one place but in two.

The comparison with two **other** heads matters as much as the result. Without it, you could not say whether these two are special or whether any two missing heads would do the same harm.

::: idea Cut, measure, compare
Remove a part, measure on many cases, and remove a similar part as a comparison. One example proves nothing. A part without effect may still matter, because another part can do its job.
:::

## Read the guess halfway

Every block only adds to the [road](@norm-residual). So you can take the row after any block, send it through the last norm and the embedding table, and see what the model would say at that point. This trick is called the **logit lens**.

```python run hl=9-10
from minnow import load, tokenizer
import torch

m, tok = load(), tokenizer()
ids = tok.encode("Kabir was hungry. Dev gave Kabir some").ids
with torch.no_grad():
    x = m.model.embed_tokens(torch.tensor([ids]))
    for i in range(5):
        row = m.model.norm(x[0, -1])
        chance = (row @ m.model.embed_tokens.weight.T).softmax(-1)
        best = [f"{tok.decode([int(j)]).strip()} {p:.2f}"
                for p, j in zip(*chance.topk(3))]
        print("start  " if i == 0 else f"block {i}", best)
        if i < 4:
            x = m.model.layers[i](x)
```

At the start the row is still the word "some" itself. After block 2 the first pieces of foods come up: "c" for cake or cheese, "n" for nuts, "bread". The model knows by then that a food must follow, but not yet which one. Only block 4 settles on "b" for bananas, and is sure at once.

Be careful with this lens. The middle rows were never trained to be read this way. A later study calls it useful but often brittle, and got more reliable results with a small trained helper for each block.

## What nobody can say yet

Minnow is a village, and you found two of its workers. In larger models researchers have found similar parts, such as **induction heads**: heads that find an earlier place where the same word stood and copy what came next. For small models without feed-forward layers there is good evidence that such heads cause learning from the context. For large models the evidence is weaker, as the authors say themselves.

What can't be done today is to read a large model like a program: to say completely why it gave this answer, or to prove that it will never give a certain one. Weights being open means that anyone may look. It does not mean that anyone understands all of it.

::: trap "The model explains itself, I can ask it why"
You can ask a chat model for its reasons, and it will write some. That text comes from the same next-token machine and is a plausible story. It is not a reading of the weights. Cutting a head is evidence. An answer about itself is not.
:::

::: exercise Which block matters most for foods?
Silence all four heads of one block at a time, and count for how many of the 40 people the first piece of the food after "Someone gave ... some" is still right.
---
```python run
from minnow import load, tokenizer
from corpus import PEOPLE
import torch

tok = tokenizer()
cases = [(torch.tensor([tok.encode(f"Someone gave {a} some").ids]),
          tok.encode(" " + f[2]).ids[0]) for a, f in PEOPLE.items()]
with torch.no_grad():
    for block in range(4):
        m = load()
        m.model.layers[block].self_attn.o_proj.weight.zero_()
        right = sum(int(m(x)[0, -1].argmax()) == y for x, y in cases)
        print(f"block {block + 1} without attention: {right} of 40")
```
Block 2. This fits the map in [Four small looks](@many-heads), where head 1 of block 2 gave the name 0.84 of its look. In blocks 3 and 4 heads look at the name as hard, yet Minnow hardly needs them for this. Looking at the map alone, you could not have known that.
:::

::: quiz You switch off one head and nothing changes. What can you conclude?
- [ ] The head does nothing and can be deleted
- [x] The head is not needed for this test, but it may be doing a job that others can also do
- [ ] The model has stored the head's work in the embedding table
---
Heads 2.3 and 2.4 show it: each one alone is hardly missed, and together they are essential. Before you delete anything, test combinations and many kinds of text.
:::

::: recap
- With open weights you can remove a part and measure what breaks.
- Two heads of Minnow decide between He and She, and each can stand in for the other.
- The logit lens reads the guess after every block, roughly.
- Parts can be tested. A large model as a whole can't yet be read like a program.
:::
