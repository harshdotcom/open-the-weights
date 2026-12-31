---
title: A list of numbers is a direction
lead: "Multiply in pairs, then add: one small sum tells how much two lists of numbers agree. A model does it billions of times, and you can do it on paper."
docs: torch.matmul (the dot product of two lists) | https://docs.pytorch.org/docs/2.16/generated/torch.matmul.html; Efficient Estimation of Word Representations in Vector Space | https://arxiv.org/abs/1301.3781
---
::: strip
```fig h=260 alt="Four people as arrows. Asha and Ravi point in a similar direction, Dev points the opposite way of Asha, Tara stands at a right angle to Asha."
const X = v => 180 + v * 48, Y = v => 132 - v * 48;
line(30, Y(0), 330, Y(0), {c:'line'}); line(X(0), 30, X(0), 236, {c:'line'});
arrow([X(0), Y(0)], [X(2), Y(1)], {c:'pos', sw:3}); t(X(2) + 8, Y(1) + 2, 'Asha', {a:'start', b:true});
arrow([X(0), Y(0)], [X(1), Y(2)], {c:'pos', sw:3}); t(X(1) + 8, Y(2) + 2, 'Ravi', {a:'start', b:true});
arrow([X(0), Y(0)], [X(-2), Y(-1)], {c:'neg', sw:3}); t(X(-2) - 6, Y(-1) + 18, 'Dev', {b:true});
arrow([X(0), Y(0)], [X(1), Y(-2)], {c:'soft', sw:3}); t(X(1) + 8, Y(-2) + 6, 'Tara', {a:'start', b:true});
t(334, Y(0) + 20, 'sweet food', {a:'end', size:13, c:'soft'}); t(180, 22, 'animals', {size:13, c:'soft'});
```
Two numbers for each person: how much they like sweet food, and how much they like animals. Two numbers make an arrow.

```fig h=260 alt="The dot product of Asha with the others: Ravi plus 4, Tara 0, Dev minus 5."
t(180, 28, 'how much do they agree with Asha?', {b:true});
const z = 172, u = 26; line(z, 50, z, 214, {c:'soft'});
[['Ravi', 4, 'pos'], ['Tara', 0, 'soft'], ['Dev', -5, 'neg']].forEach(([n, v, c], i) => { const y = 78 + i * 52; if (v) box(Math.min(z, z + v * u), y - 11, Math.abs(v) * u, 22, '', {fill:c, r:3}); else dot(z, y, 6, 'soft'); t(v < 0 ? z + 14 : z - 14, y + 5, n, {a: v < 0 ? 'start' : 'end'}); t(z + v * u + (v < 0 ? -18 : 18), y + 5, (v > 0 ? '+' : v < 0 ? '\u2212' : '') + Math.abs(v), {a: v < 0 ? 'end' : 'start', mono:true, b:true}); });
t(180, 242, 'same way: above 0, opposite: below 0', {size:14, c:'soft'});
```
One number says it: agree, nothing in common, or opposite.
:::

## Lists you can compare

A list of numbers is called a **vector**. Its length in this lesson is 2, so that you can draw it. Minnow uses vectors of 64 numbers for each token, and large models use thousands. The sums stay the same.

In our example the first number is "likes sweet food" and the second "likes animals". Below zero means "does not like".

| | sweet food | animals |
|---|---|---|
| Asha | 2 | 1 |
| Ravi | 1 | 2 |
| Dev | -2 | -1 |
| Tara | 1 | -2 |

## Multiply in pairs, then add

The **dot product** compares two vectors. Multiply the first numbers, multiply the second numbers, and add the results.

::: steps Asha and Ravi, number by number
```fig h=200 alt="Asha has 2 and 1, Ravi has 1 and 2, written under each other."
t(180, 26, 'write them under each other', {b:true});
grid(130, 48, [[2, 1]], {cw:60, ch:40, show:0, size:18, max:2, rl:['Asha'], ls:14, lm:false}); grid(130, 98, [[1, 2]], {cw:60, ch:40, show:0, size:18, max:2, rl:['Ravi'], ls:14, lm:false});
```
Both lists have the same length. That is a must.

```fig h=200 alt="The products of each pair are 2 and 2."
t(180, 26, 'multiply each pair', {b:true});
grid(130, 48, [[2, 1]], {cw:60, ch:40, show:0, size:18, max:2, rl:['Asha'], ls:14, lm:false}); grid(130, 98, [[1, 2]], {cw:60, ch:40, show:0, size:18, max:2, rl:['Ravi'], ls:14, lm:false});
t(160, 166, '2', {mono:true, size:19, c:'hot', b:true}); t(220, 166, '2', {mono:true, size:19, c:'hot', b:true}); t(122, 165, 'products', {a:'end', size:14, c:'soft'});
```
2 x 1 = 2, and 1 x 2 = 2.

```fig h=200 alt="The two products are added: 4."
t(180, 26, 'add', {b:true});
grid(130, 48, [[2, 1]], {cw:60, ch:40, show:0, size:18, max:2, rl:['Asha'], ls:14, lm:false}); grid(130, 98, [[1, 2]], {cw:60, ch:40, show:0, size:18, max:2, rl:['Ravi'], ls:14, lm:false});
t(160, 166, '2', {mono:true, size:19, c:'soft'}); t(190, 166, '+', {mono:true, size:19, c:'soft'}); t(220, 166, '2', {mono:true, size:19, c:'soft'}); t(248, 166, '=', {mono:true, size:19, c:'soft'}); t(282, 168, '4', {mono:true, size:25, c:'pos', b:true});
```
The dot product is 4. Above zero: they like similar things.
:::

::: hand Asha with Dev, Asha with Tara
Calculate both dot products from the table. What do the results say?
---
Asha and Dev: 2 x (-2) + 1 x (-1) = -4 - 1 = **-5**. They are opposites.

Asha and Tara: 2 x 1 + 1 x (-2) = 2 - 2 = **0**. They agree on sweet food and disagree on animals, and the two cancel out. Their arrows stand at a right angle.
:::

```python run type
import torch

asha = torch.tensor([2., 1.])
others = {"Ravi": [1., 2.], "Dev": [-2., -1.], "Tara": [1., -2.]}

for name, v in others.items():
    v = torch.tensor(v)
    by_hand = sum(a * b for a, b in zip(asha, v))
    print(f"{name:5} by hand {by_hand:4.0f}   with @ {asha @ v:4.0f}")
```

In PyTorch, the library most models are written in, `@` does the whole sum. A **tensor** is its word for any block of numbers: a list, a table, or a stack of tables.

::: idea Where you will meet it again
The dot product is the question "do these two fit?". A model asks it when it chooses which earlier word to [look at](@attention-idea), and again when it gives a score to every possible next token.
:::

## Long arrows shout

A dot product also grows when a vector gets longer. If you want to compare only the directions, divide by both lengths. The result is the **cosine similarity**, always between -1 and 1. The length of an arrow comes from Pythagoras: the square root of the sum of the squares.

```python run
import torch

asha, ravi = torch.tensor([2., 1.]), torch.tensor([1., 2.])
loud = 10 * ravi

for name, v in [("Ravi", ravi), ("Ravi x 10", loud)]:
    cosine = asha @ v / (asha.norm() * v.norm())
    print(f"{name:10} dot {asha @ v:4.0f}   cosine {cosine:.2f}")
```

Ravi times ten has the same taste, only written larger. The dot product goes from 4 to 40, the cosine stays at 0.80.

::: trap "In a real model, number 17 means sweet"
We gave each number a meaning to learn the sum. In a trained model nobody does that. The meaning is in directions that use many numbers at once, and a single number has in general no name.
:::

::: predict Take two random vectors. How far from a right angle are they, with 2, 64 and 4,096 numbers?
```python run
import torch
torch.manual_seed(0)

for size in (2, 64, 4096):
    a, b = torch.randn(1000, size), torch.randn(1000, size)
    cos = torch.cosine_similarity(a, b).abs()
    print(f"{size:5} numbers: average |cosine| {cos.mean():.3f}")
```
---
In two dimensions random arrows often point in similar or opposite directions. With thousands of numbers they are nearly always close to a right angle (cosine near 0). So a long vector has room for very many directions that hardly disturb each other. This is one reason why wide models can keep so many things apart.
:::

::: exercise Who is the best match for Tara?
Add Meera with the numbers [2, -1]. Find the person with the highest dot product with Tara, without looking at the drawing.
---
```python run
import torch

people = {"Asha": [2., 1.], "Ravi": [1., 2.], "Dev": [-2., -1.],
          "Meera": [2., -1.]}
tara = torch.tensor([1., -2.])

table = torch.tensor(list(people.values()))   # one person per row
for name, s in zip(people, table @ tara):
    print(f"{name:6} {s:4.0f}")
```
Meera, with 2 x 1 + (-1) x (-2) = 4. Notice that `table @ tara` compared four people in one go. That is the next lesson.
:::

::: quiz The dot product of two vectors is 0. What does that mean?
- [ ] Both vectors are full of zeros
- [ ] The two vectors are equal
- [x] In sum they neither agree nor disagree
---
Their arrows stand at a right angle. Zeros in both lists would also give 0, but normal lists of numbers can give it too, as Asha and Tara show.
:::

::: recap
- A vector is a list of numbers, and you can think of it as an arrow.
- Dot product: multiply in pairs, add. Above 0 agrees, below 0 opposes.
- Cosine similarity is the same comparison without the length.
:::
