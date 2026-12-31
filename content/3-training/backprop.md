---
title: All slopes in one backward pass
lead: "Walk once forward to get the loss, then once backward to get every slope. You do it with a pencil on five numbers, then write the machine in 30 lines."
docs: Autograd mechanics, PyTorch 2.16 | https://docs.pytorch.org/docs/2.16/notes/autograd.html
---
::: strip
```fig h=250 alt="Numbers flow forward from the weights to the loss, and slopes flow backward from the loss to the weights."
t(180, 24, 'there and back', {b:true});
const b = [[20, 'weights'], [140, 'layers'], [260, 'loss']].map(([x, s]) => box(x, 98, 80, 54, s, {fill: s === 'loss' ? 'hot' : 'card'}));
arrow([60, 94], [180, 94], {bend:-.25, c:'neg'}); arrow([180, 94], [300, 94], {bend:-.25, c:'neg'}); t(180, 60, 'forward: values', {c:'neg', size:14.5});
arrow([300, 156], [180, 156], {bend:-.25, c:'pos'}); arrow([180, 156], [60, 156], {bend:-.25, c:'pos'}); t(180, 200, 'backward: slopes', {c:'pos', size:14.5});
t(180, 234, 'one trip each way, for all weights together', {size:14, c:'soft'});
```
Forward, each layer hands a value to the next. Backward, each layer hands back a slope.

```fig h=250 alt="Finding slopes by nudging takes 435,328 runs, a backward pass takes one forward and one backward trip."
t(180, 24, 'cost of one step for Minnow', {b:true});
box(20, 48, 320, 74, '435,328 runs', {b:true, size:20, sub:'nudge each weight up and down'});
box(20, 146, 320, 74, '1 run forward, 1 run back', {b:true, size:20, fill:'pos', sub:'backpropagation'});
```
Without this trick there would be no large models.
:::

## The chain rule, on five numbers

Take the smallest network there is: one input, two weights, one output. `y = w * x + b`, and the loss is the squared distance to the target.

The whole method rests on one question, asked again at every step: *if this number grows a little, how much does the next one grow?* Then multiply the answers along the way. That is the **chain rule**.

::: steps Forward, then back
```fig h=250 alt="Forward: w 1.5 times x 2 is 3, plus b 1 is 4, the loss against 6 is 4."
const X = [44, 134, 226, 316];
t(180, 26, 'forward: find the loss', {b:true, c:'neg'});
box(14, 56, 60, 46, 'w = 1.5', {size:14}); box(14, 126, 60, 46, 'x = 2', {size:14, fill:'sand'}); box(104, 90, 60, 46, '3', {b:true, fill:'neg'}); box(196, 90, 60, 46, '4', {b:true, fill:'neg'}); box(288, 90, 60, 46, '4', {b:true, fill:'hot'}); box(196, 172, 60, 40, 'b = 1', {size:14});
arrow([74, 82], [103, 106]); arrow([74, 146], [103, 122]); arrow([164, 113], [195, 113]); arrow([226, 171], [226, 138]); arrow([256, 113], [287, 113]);
t(134, 80, 'w · x', {size:14}); t(226, 80, '+ b', {size:14}); t(318, 80, 'loss', {size:14}); t(318, 158, '(4 \u2212 6)²', {size:14, c:'soft'}); t(180, 238, 'the target is 6', {size:14, c:'soft'});
```
1.5 times 2 is 3. Plus 1 is 4. The target is 6, so the loss is (4 - 6)² = 4. Keep all these numbers: the way back needs them.

```fig h=250 alt="Backward through the square: the slope of the loss for the output is minus 4."
t(180, 26, 'back through the square', {b:true, c:'pos'});
box(14, 56, 60, 46, 'w = 1.5', {size:14}); box(14, 126, 60, 46, 'x = 2', {size:14, fill:'sand'}); box(104, 90, 60, 46, '3'); box(196, 90, 60, 46, '4', {b:true, fill:'pos'}); box(288, 90, 60, 46, '4', {b:true, fill:'hot'}); box(196, 172, 60, 40, 'b = 1', {size:14});
arrow([287, 113], [258, 113], {c:'pos', sw:2.5}); t(226, 78, 'slope \u22124', {c:'pos', b:true}); t(316, 158, '2 · (4 \u2212 6)', {size:14, c:'soft'}); t(180, 238, 'a larger output would lower the loss', {size:14, c:'soft'});
```
The slope of a square is two times what is inside: 2 · (4 - 6) = -4.

```fig h=250 alt="Backward through the plus: both inputs receive the slope minus 4 unchanged."
t(180, 26, 'back through the plus', {b:true, c:'pos'});
box(14, 56, 60, 46, 'w = 1.5', {size:14}); box(14, 126, 60, 46, 'x = 2', {size:14, fill:'sand'}); box(104, 90, 60, 46, '3', {b:true, fill:'pos'}); box(196, 90, 60, 46, '4', {fill:'card'}); box(288, 90, 60, 46, '4', {fill:'hot'}); box(196, 172, 60, 40, 'b = 1', {size:14, fill:'pos'});
arrow([195, 113], [166, 113], {c:'pos', sw:2.5}); arrow([226, 138], [226, 170], {c:'pos', sw:2.5}); t(134, 78, 'slope \u22124', {c:'pos', b:true}); t(262, 197, 'slope \u22124', {c:'pos', b:true, a:'start'}); t(180, 238, 'a sum passes the slope on, unchanged', {size:14, c:'soft'});
```
If one part of a sum grows by 1, the sum grows by 1. So the slope goes through as it is. `b` has its answer: -4.

```fig h=250 alt="Backward through the product: the slope for w is minus 4 times x, minus 8."
t(180, 26, 'back through the product', {b:true, c:'pos'});
box(14, 56, 60, 46, 'w = 1.5', {size:14, fill:'pos'}); box(14, 126, 60, 46, 'x = 2', {size:14, fill:'sand'}); box(104, 90, 60, 46, '3'); box(196, 90, 60, 46, '4'); box(288, 90, 60, 46, '4', {fill:'hot'}); box(196, 172, 60, 40, 'b = 1', {size:14});
arrow([103, 106], [76, 82], {c:'pos', sw:2.5}); t(84, 50, 'slope \u22128', {c:'pos', b:true, a:'start'}); t(180, 238, '\u22124 times the other number, x = 2', {size:14, c:'soft'});
```
If `w` grows by 1, the product grows by `x`, which is 2. So the slope of `w` is -4 · 2 = -8. The way back needed a value from the way forward.
:::

::: hand Take one step
Move `w` and `b` against their slopes with a step size of 0.05. What are the new output and the new loss?
---
`w` = 1.5 + 0.05 · 8 = 1.9 and `b` = 1 + 0.05 · 4 = 1.2. The output is 1.9 · 2 + 1.2 = 5.0, and the loss is (5 - 6)² = 1. It was 4.
:::

## A learning machine in 30 lines

PyTorch does the same with tables in place of single numbers. While your code runs forward, it writes down every operation. `backward()` reads the notes from the end to the start. Here is that idea without any library.

```python run type file=tiny.py
class Num:
    """A number that remembers how it was made."""
    def __init__(self, value, made_from=()):
        self.value, self.slope = value, 0.0
        self.made_from = made_from          # pairs: (number, its share)

    def __add__(self, o):
        return Num(self.value + o.value, [(self, 1.0), (o, 1.0)])

    def __mul__(self, o):
        return Num(self.value * o.value, [(self, o.value), (o, self.value)])

    def backward(self):
        order, seen = [], set()
        def visit(n):
            if n not in seen:
                seen.add(n)
                for child, _ in n.made_from:
                    visit(child)
                order.append(n)
        visit(self)
        self.slope = 1.0
        for n in reversed(order):           # from the loss to the weights
            for child, share in n.made_from:
                child.slope += n.slope * share

if __name__ == "__main__":
    w, x, b = Num(1.5), Num(2.0), Num(1.0)
    miss = w * x + b + Num(-6.0)
    loss = miss * miss
    loss.backward()
    print("loss", loss.value, " slope of w", w.slope, " slope of b", b.slope)
```

The same numbers as with the pencil. Look at `+=` in the last line of `backward`: a number that is used in two places gets a slope from both, and they add up. In a transformer this happens all the time, for example wherever a [residual path](@norm-residual) splits.

```python run
import torch

w, b = torch.tensor(1.5, requires_grad=True), torch.tensor(1.0, requires_grad=True)
loss = (w * 2.0 + b - 6.0) ** 2
loss.backward()
print("PyTorch: slope of w", w.grad.item(), " slope of b", b.grad.item())
print("the last note it took:", type(loss.grad_fn).__name__)
```

## What it costs

Backward needs the values from the way forward, so they must stay in memory until the way back has used them. That is why **training needs much more memory than inference**, even before the optimiser comes in.

It also needs time. In a layer, forward multiplies the table of weights once with the data. Backward does it twice: once to find the slopes of the weights, once to hand a slope to the layer before. So one training step is about three times the work of reading the same text.

::: trap Forgetting to empty the slopes
`backward()` adds to `.grad`. It does not replace what is there. Without `optimizer.zero_grad()` in every step, today's slopes are mixed with all old ones. The model learns worse, sometimes not at all, and no error message tells you. Sometimes you want this on purpose, to build a large batch out of small ones: see [Save memory](@save-memory).
:::

::: exercise Use a number twice
With your `Num`, find the slope of `w` for `w * w * w` at `w = 2`. Check: the slope of w³ is 3 · w².
---
```python run with=tiny.py
from tiny import Num

w = Num(2.0)
y = w * w * w
y.backward()
print("value", y.value, " slope", w.slope, " expected", 3 * 2.0 ** 2)
```
The slope of `w` was collected from three places.
:::

::: quiz Why does training a model take more memory than running it, even if you never save anything?
- [ ] The weights are stored twice for safety
- [x] Values from the forward pass must be kept until the backward pass has used them
- [ ] The text is longer in training
---
To send a slope back through a product, you need the other number of that product. So the results of all layers wait in memory until the way back.
:::

::: recap
- Forward: compute the loss and keep the values on the way.
- Backward: start with slope 1 at the loss, multiply by each step's share, add up where paths meet.
- One backward pass gives the slope of every weight.
- A training step costs about three times the work of a forward pass, and much more memory.
:::
