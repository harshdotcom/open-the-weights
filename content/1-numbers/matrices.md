---
title: Many comparisons in one table
lead: "Put many lists in one table and compare them all at once. This one operation is nearly all the work of a language model, and the reason why GPUs matter."
docs: torch.matmul | https://docs.pytorch.org/docs/2.16/generated/torch.matmul.html
---
::: strip
```fig h=250 alt="A table with three rows times a list of two numbers gives a list of three numbers; the second row makes the second result."
t(180, 26, 'each row meets the list', {b:true});
grid(28, 62, [[2, 1], [1, 2], [-2, -1]], {cw:46, ch:44, show:0, size:17, max:5});
grid(170, 84, [[1], [2]], {cw:46, ch:44, show:0, size:17, max:5});
grid(272, 62, [[4], [5], [-4]], {cw:50, ch:44, show:0, size:17, max:5});
path('M28 106h92v44h-92z', {c:'hot', sw:2.5}); path('M272 106h50v44h-50z', {c:'hot', sw:2.5});
t(145, 134, 'x', {c:'soft', size:18}); t(244, 134, '=', {c:'soft', size:18});
t(180, 226, '1 x 1 + 2 x 2 = 5', {mono:true, c:'hot'});
```
Three rows, so three dot products. The yellow row gives the yellow result.

```fig h=250 alt="Shapes: a table of 3 by 2 times a table of 2 by 4 gives a table of 3 by 4. The two inner numbers must be equal."
t(180, 26, 'do the shapes fit?', {b:true});
const cells = (x, y, r, c, v) => { for (let i = 0; i < r; i++) for (let j = 0; j < c; j++) heat(v, 1, x + j * 25, y + i * 25, 25, 25, 3, 3); };
cells(16, 78, 3, 2, -.8); cells(98, 90, 2, 4, -.4); cells(238, 78, 3, 4, .85);
t(41, 66, '3 x 2', {mono:true}); t(148, 66, '2 x 4', {mono:true}); t(288, 66, '3 x 4', {mono:true, b:true});
t(82, 121, '@', {c:'soft', size:18}); t(218, 121, '=', {c:'soft', size:18});
t(180, 200, 'the inner numbers must be equal: 2 = 2', {size:14, c:'hot'}); t(180, 224, 'the outer numbers remain: 3 and 4', {size:14, c:'soft'});
```
Before any sum, look at the shapes. They tell you whether it works and what comes out.
:::

## One row, one question

A table of numbers is called a **matrix**. Its shape is always "rows x columns". When you multiply a matrix by a vector, each row makes one [dot product](@vectors) with it.

Read a row as a question that the model asks, and the result as the answer. In Minnow, the table `up_proj` has 176 rows of 64 numbers: 176 questions to every token, with one number as the answer to each.

::: hand Finish the table
A matrix with the rows [1, 0], [0, 3], [2, 2] meets the vector [4, 5]. What comes out?
---
- row 1: 1 x 4 + 0 x 5 = **4** (it copies the first number)
- row 2: 0 x 4 + 3 x 5 = **15** (it takes the second number three times)
- row 3: 2 x 4 + 2 x 5 = **18** (it mixes both)

The matrix has shape 3 x 2, the vector has 2 numbers, so the result has 3.
:::

## Two tables at once

A text has many tokens. Put their vectors in one table, and one multiplication handles them all. Here it is written out with loops, then with `@`.

```python run type hl=7-10
import torch

A = torch.tensor([[2., 1.], [1., 2.], [-2., -1.]])      # 3 x 2
B = torch.tensor([[1., 0., 3., 1.], [2., 1., 0., 1.]])  # 2 x 4

C = torch.zeros(3, 4)
for row in range(3):
    for col in range(4):
        for k in range(2):
            C[row, col] += A[row, k] * B[k, col]

print(C)
print("same as A @ B:", torch.equal(C, A @ B))
print("multiplications:", 3 * 4 * 2)
```

The cell in row 1, column 1 of the result needs only row 1 of A and column 1 of B. No cell waits for another cell. So 12 people could calculate the 12 cells at the same time. A GPU works with thousands of such helpers, which is the whole subject of [Why a GPU](@why-gpu).

::: idea Count the work
A matrix product of shapes a x b and b x c needs a x b x c multiplications. With this rule you can estimate the work of any model.
:::

## How much of the model is this?

Every weight table of Minnow is used once for each token: one multiplication for each number in it. Only the small norm lists are not matrices.

```python run
from minnow import load

m = load()
tables = sum(p.numel() for p in m.parameters() if p.dim() == 2)
lists = sum(p.numel() for p in m.parameters() if p.dim() == 1)
print(f"in matrices {tables:,}, in lists {lists:,}")
print(f"{tables / (tables + lists):.1%} of the weights are in matrices")
print("one table:", tuple(m.model.layers[0].mlp.up_proj.weight.shape))
```

For one token, Minnow does about 217,000 multiplications with its weights. An ordinary model with 8 billion weights does about 8 billion, for every single token it writes. ([Models with experts](@experts) use only a part of their weights each time.)

::: predict 2,000 token vectors go through one table, first one by one, then all in one call. Same result? Same time?
```python run vary
import time, torch
from minnow import load

W = load().model.layers[0].mlp.up_proj.weight.detach()   # 176 x 64
x = torch.randn(2000, 64)

t = time.perf_counter()
one = torch.stack([W @ v for v in x])
t1 = time.perf_counter()
together = x @ W.T
t2 = time.perf_counter()
print("same numbers:", torch.allclose(one, together, atol=1e-4))
print(f"one by one {1000 * (t1 - t):.1f} ms, together {1000 * (t2 - t1):.1f} ms")
```
---
The numbers are the same up to tiny rounding, and one call is many times faster even on an ordinary processor. It keeps the arithmetic units busy instead of starting 2,000 small jobs. Serving many people at once uses the same effect.
:::

`W.T` is the table with rows and columns exchanged. W has the shape 176 x 64. Here the token vectors are rows of 64, so W must be turned round to 64 x 176: then the inner numbers are both 64.

::: trap Shapes that do not fit
Most errors in your first model code look like this one. Read the two shapes in the message and compare the two inner numbers.

```python error=RuntimeError
import torch

A = torch.zeros(3, 2)
B = torch.zeros(4, 2)
print(A @ B)
```
The inner numbers are 2 and 4. `A @ B.T` would work and give 3 x 4. But ask first which side holds the tokens, because a wrong exchange can also fit by accident and give nonsense without any error.
:::

::: exercise Follow the shape
A text of 12 tokens is a table of 12 x 64. It goes through `up_proj` (64 numbers in, 176 out) and then `down_proj` (176 in, 64 out). Which shapes appear, and how many multiplications are needed?
---
```python run
import torch
from minnow import load

mlp = load().model.layers[0].mlp
x = torch.randn(12, 64)
wide = x @ mlp.up_proj.weight.T
back = wide @ mlp.down_proj.weight.T
print(tuple(x.shape), "->", tuple(wide.shape), "->", tuple(back.shape))
print(f"{12 * 64 * 176 + 12 * 176 * 64:,} multiplications")
```
The number of tokens, 12, never changes. Only the width does.
:::

::: quiz A has shape 100 x 64 and B has shape 64 x 512. What is the shape of A @ B?
- [x] 100 x 512
- [ ] 64 x 64
- [ ] It does not work, 100 and 512 are different
---
The inner numbers are both 64, so it works, and the outer numbers 100 and 512 remain. This is how Minnow would score 512 possible tokens for each of 100 places.
:::

::: recap
- A matrix times a vector is one dot product for each row.
- Inner numbers must be equal, outer numbers remain.
- a x b x c multiplications, and no cell waits for another. That is why GPUs fit so well.
:::
