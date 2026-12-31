---
title: Move one weight and watch
lead: "Take a trained model, change a single number out of 217,664, and measure the loss again. The slope you find is what every training step is made of."
docs: Autograd mechanics, PyTorch 2.16 | https://docs.pytorch.org/docs/2.16/notes/autograd.html
---
::: strip
```fig h=260 alt="The loss for different values of one weight makes a valley; at the present value it slopes upward."
const P = [[-3.21, 1.404], [-2.21, 1.080], [-1.21, .566], [-.71, .626], [-.21, .746], [.29, .875], [.79, 1.004], [1.79, 1.322], [2.79, 1.765]];
const q = plot(50, 46, 290, 158, [{p:P, c:'neg', dots:true}], {x0:-3.3, x1:2.9, y0:.4, y1:1.9, xt:[[-3, '\u22123'], [-1, '\u22121'], [1, '1']], yt:[[.5, '0.5'], [1, '1.0'], [1.5, '1.5']], xl:'value of this one weight', yl:'loss'});
const e = q.at(-.21, .746); dot(e[0], e[1], 7, 'hot'); t(e[0] + 8, e[1] + 19, 'here now', {size:14, c:'hot', a:'start'});
```
Measured on Minnow: one weight, nine values, nine losses. The valley is on the left.

```fig h=260 alt="Close to the present value the curve looks like a straight line. A step of 0.02 to the right raises the loss by 0.0051."
t(180, 24, 'the same place, much closer', {b:true});
line(40, 190, 320, 80, {c:'neg', sw:3}); dot(180, 135, 7, 'hot');
line(180, 135, 290, 135, {c:'soft', dash:true}); line(290, 135, 290, 91.8, {c:'pos', sw:2.5});
t(235, 156, 'weight + 0.02', {size:14}); t(282, 62, 'loss + 0.0051', {size:14, c:'pos', a:'end'}); t(180, 236, 'slope = 0.0051 / 0.02 = 0.26', {size:14.5});
```
Up close, a curve looks straight. Its slope says which way is down.
:::

## Turn one screw

Think of the model as a machine with 217,664 screws. You want to know whether to turn one of them left or right. Try it: turn it a very little to each side and measure the loss both times.

```python run hl=14-19
from minnow import load, tokenizer
import torch, torch.nn.functional as F

model, tok = load(), tokenizer()
text = "Zoya has a white horse. The horse follows Zoya everywhere."
ids = torch.tensor([[0] + tok.encode(text).ids + [0]])

def loss():
    return F.cross_entropy(model(ids[:, :-1])[0], ids[0, 1:])

table, row = model.model.embed_tokens.weight, tok.encode("Zoya").ids[0]
with torch.no_grad():
    start = table[row, 6].item()             # number 6 in the row of "Zoya"
    table[row, 6] = start + 0.01
    up = loss().item()
    table[row, 6] = start - 0.01
    down = loss().item()
    table[row, 6] = start                    # put it back
slope = (up - down) / 0.02
print(f"weight {start:.3f}, loss {loss().item():.4f}, slope {slope:.3f}")
```

The slope is positive. Going right raises the loss, so this weight should go **left**, and that is what the first picture shows.

::: widget one-weight
Here Minnow runs in your browser. Drag the weight, look at the slope, then let the button take steps for you.
:::

## All the slopes at once

Two runs of the model gave the slope of one weight. For every weight that would be 435,328 runs, for a single step of training. Nobody trains like that.

There is a method that finds **all** slopes in the time of about three runs. It is called backpropagation, and the [next lesson](@backprop) opens it. Here is only the result: one call, and every weight has its slope.

```python run
from minnow import load, tokenizer
import torch, torch.nn.functional as F

model, tok = load(), tokenizer()
text = "Zoya has a white horse. The horse follows Zoya everywhere."
ids = torch.tensor([[0] + tok.encode(text).ids + [0]])
F.cross_entropy(model(ids[:, :-1])[0], ids[0, 1:]).backward()

row = tok.encode("Zoya").ids[0]
print("the same slope:", round(model.model.embed_tokens.weight.grad[row, 6].item(), 3))
print("slopes found:  ", f"{sum(p.grad.numel() for p in model.parameters()):,}")
q = model.model.layers[0].self_attn.q_proj.weight.grad[:3, :4]
print("some of the first query table:\n", (q * 1000).round(decimals=2), "/ 1000")
```

The list of all slopes is called the **gradient**. It has as many numbers as the model has weights. Most of them are close to zero: for this sentence, most screws hardly matter.

::: idea The rule of learning
Move each weight a little against its slope. Slope up to the right: go left. Slope up to the left: go right. Steep: go further. Flat: stay.
:::

::: predict You pull our one weight a full 1.0 to the left. The loss of the sentence about Zoya falls. What happens to 60 other stories?
```python run
from minnow import load, tokenizer
from corpus import stories
import torch, torch.nn.functional as F

model, tok = load(), tokenizer()

def loss(text):
    ids = torch.tensor([[0] + tok.encode(text).ids + [0]])
    return F.cross_entropy(model(ids[:, :-1])[0], ids[0, 1:]).item()

zoya = "Zoya has a white horse. The horse follows Zoya everywhere."
rest = stories(60, seed=99)
table, row = model.model.embed_tokens.weight, tok.encode("Zoya").ids[0]
with torch.no_grad():
    for name in ["before", "after"]:
        print(f"{name:7} Zoya {loss(zoya):.3f}   others "
              f"{sum(map(loss, rest)) / 60:.3f}")
        table[row, 6] -= 1.0
```
---
The one sentence gets better, and the village gets worse. A weight is shared by everything the model does. This is why training looks at many texts at once and takes small steps: the slope of one sentence is an opinion, the slope of a thousand is closer to the truth.
:::

::: trap Trusting the slope too far
A slope is measured at one point. It is right for a small step and says nothing about a large one. In the picture above, going left helps until about −1.2, and after that the loss climbs again. How large a step may be is a question of its own: the [learning rate](@learning-rate).
:::

::: quiz The slope of a weight is −0.4. What should training do with this weight?
- [ ] Make it smaller
- [x] Make it a little larger
- [ ] Set it to zero, because the slope is negative
---
A negative slope means that the loss falls when the weight grows. Moving against the slope means moving up.
:::

::: recap
- The slope of a weight says how the loss changes when that weight moves a little.
- You can find it with two runs, or read it from `.grad` after `backward()`.
- The gradient is the list of all slopes, one for each weight.
- A step goes against the slope, and it must be small.
:::
