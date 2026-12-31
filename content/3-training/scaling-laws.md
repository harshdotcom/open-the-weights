---
title: Bigger model or more text?
lead: "With a fixed budget you can train a large model for a short time or a small one for a long time. You run the experiment, and see why small models of today are trained far past the famous rule."
docs: Scaling Laws for Neural Language Models (2020) | https://arxiv.org/abs/2001.08361; Training Compute-Optimal Large Language Models, Chinchilla (2022) | https://arxiv.org/abs/2203.15556
---
::: strip
```fig h=280 alt="Loss for three model sizes at two budgets. With the small budget the smallest model wins, with ten times the budget the middle one wins."
const q = plot(44, 42, 290, 172, [{p:[[19856, 2.02], [62752, 3.16], [217664, 4.75]], c:'neg', dots:true, sw:3}, {p:[[19856, .71], [62752, .70], [217664, .85]], c:'pos', dots:true, sw:3}], {xlog:true, x0:14000, x1:300000, y0:0, y1:5, xt:[[19856, '20K'], [62752, '63K'], [217664, '218K']], yt:[[0, '0'], [2, '2'], [4, '4']], xl:'weights in the model', yl:'loss at the end'});
ring(...q.at(19856, 2.02), 9, {c:'hot', sw:2.5}); ring(...q.at(62752, .70), 9, {c:'hot', sw:2.5});
t(198, 72, 'small budget', {c:'neg', size:14, a:'end'}); t(206, 168, 'ten times the budget', {c:'pos', size:14, a:'middle'});
```
Measured on three sizes of Minnow. Each line is one budget. The best size moves right when the budget grows.

```fig h=280 alt="Tokens read for each weight: Gopher 1, Chinchilla 20, Llama 3.1 405B 37, SmolLM3 3,700, LFM3 1.7B 12,700."
t(180, 24, 'tokens read for each weight', {b:true});
bars(6, 44, [['Gopher', Math.log10(1.07) + .25, 'neg'], ['Chinchilla', Math.log10(20) + .25, 'hot'], ['Llama 3.1 405B', Math.log10(37) + .25, 'neg'], ['SmolLM3 3B', Math.log10(3733) + .25, 'neg'], ['LFM3 1.7B', Math.log10(12717) + .25, 'neg']], {w:158, lw:122, rh:40, size:14, fmt:() => ''});
[['1', 30], ['20', 0], ['37', 0], ['3,700', 0], ['12,700', 0]].forEach(([s], i) => { const v = [1.07, 20, 37, 3733, 12717][i], L = 158 * (Math.log10(v) + .25) / (Math.log10(12717) + .25); if (i < 4) t(128 + L + 8, 69 + i * 40, s, {a:'start', mono:true, size:14, c:'soft'}); else t(128 + L - 8, 69 + i * 40, s, {a:'end', mono:true, size:14, c:'on'}); });
t(180, 268, 'equal lengths here mean equal factors', {size:13.5, c:'soft'});
```
Chinchilla made 20 famous. The small models that you can download went hundreds of times further.
:::

## The budget is a product

The work of training is easy to estimate. Reading one token costs about 2 calculations per weight: one multiplication, one addition. The [way back](@backprop) costs twice as much, so 4 more. Together that makes 6:

`calculations = 6 x weights x tokens`

Both papers above use this rule. It shows the choice at once. With a fixed number of calculations, twice the weights means half the tokens.

## Try it on three sizes

The same data, the same batch size, the same budget. The large model gets few steps, the small one many.

```python run hl=24
import torch, torch.nn.functional as F
from corpus import stories
from minnow import Minnow, tokenizer

tok = tokenizer()

def as_tokens(texts):
    return torch.tensor([t for e in tok.encode_batch(texts) for t in e.ids + [0]])

def batch(source, n):
    at = torch.randint(len(source) - 48, (n,))
    rows = torch.stack([source[i:i + 49] for i in at])
    return rows[:, :-1], rows[:, 1:]

data = as_tokens(stories(6000))
torch.manual_seed(1)
x_new, y_new = batch(as_tokens(stories(300, seed=99)), 128)
for budget in [3e9, 30e9]:                      # weights x tokens
    for wide in [16, 32, 64]:
        torch.manual_seed(0)
        model = Minnow(hidden_size=wide, head_dim=wide // 4,
                       intermediate_size=wide * 11 // 4)
        weights = sum(p.numel() for p in model.parameters())
        steps = int(budget / weights / (16 * 48))
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
        for _ in range(steps):
            x, y = batch(data, 16)
            loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            end = F.cross_entropy(model(x_new).flatten(0, 1), y_new.flatten())
        print(f"budget {budget / 1e9:3.0f}  weights {weights:7,}  "
              f"tokens {steps * 768:9,}  loss {end.item():.2f}")
```

With the small budget, the smallest model wins clearly. With ten times as much, the middle one passes it. The gap is small, but when we repeated the test with two other random starts, the order was the same. The largest had too few steps in both cases. In the [full run](@train-minnow), with 15 million tokens, that size is the one that reached 0.38.

So there is no best size as such. **There is a best size for a budget.**

## What the two papers found

**Kaplan and others, 2020.** Loss falls along a smooth curve when you add weights, text or computing, over many powers of ten. The curve is flat: in their fit, ten times the computing lowers the loss by about 11%. Still, it was a strong promise: spend more, and you know in advance about how much the loss will fall. They advised to put most of a growing budget into a larger model.

**Hoffmann and others, 2022.** They trained over 400 models and corrected the advice. Weights and tokens should grow together: twice the model, twice the text. As proof they trained **Chinchilla**: 70 billion weights on 1.4 trillion tokens. It beat Gopher, which had 280 billion weights and only 0.3 trillion tokens, for about the same computing. That is where the rule of thumb "20 tokens per weight" comes from.

::: predict Chinchilla has 70 billion weights and read 1.4 trillion tokens. Gopher has 280 billion and read 0.3 trillion. Were their budgets really alike?
```python run
for name, weights, tokens in [("Gopher", 280e9, 0.3e12), ("Chinchilla", 70e9, 1.4e12)]:
    print(f"{name:10} {tokens / weights:5.1f} tokens per weight   "
          f"{6 * weights * tokens:.1e} calculations")
```
---
Close: 5.0 and 5.9 times ten to the power 23. A quarter of the weights with nearly five times the text gave the better model, and it is also four times cheaper to run.
:::

## Why small models ignore the rule

[SmolLM3](https://huggingface.co/blog/smollm3) read about 3,700 tokens for each weight, and [LFM3 1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B) about 12,700 (our division of the makers' numbers, read on 31 December 2026). By the rule of 20 that is a waste. But the rule counts only the cost of **training**. A model that thousands of people run on laptops and phones pays its training back at every use, if it can be small. So makers accept a poor deal in training to get a better small model.

Mixture-of-experts models bend the rule too, because [only some weights work on each token](@experts). [DeepSeek-V3](https://arxiv.org/abs/2412.19437) read 14.8 trillion tokens: 22 for each of its 671 billion weights, and 400 for each of the 37 billion that are active.

::: trap "More parameters means better"
Gopher had four times the weights of Chinchilla and lost. The number in the name says what the model costs to run. How good it is depends also on the text, its quality, and the training after it. Compare [test results](@leaderboards), never sizes.
:::

::: exercise Your own budget
You may use one H100, a common GPU for data centres, for 7 days. Assume it does 330 million million useful calculations a second (a third of its data sheet). How large a model could you train by the rule of 20?
---
```python run
work = 330e12 * 7 * 86400
weights = (work / (6 * 20)) ** 0.5          # work = 6 x weights x 20 x weights
print(f"{work:.1e} calculations")
print(f"{weights / 1e9:.1f} billion weights on {20 * weights / 1e9:.0f} billion tokens")
```
A real language model, but a weak one beside today's small models, which read hundreds of times more text. This is the plain reason to start from open weights and [fine-tune](@need-tuning).
:::

::: quiz You double your training budget. What does the Chinchilla result suggest?
- [ ] Twice the weights, same text
- [ ] Same weights, twice the text
- [x] About 1.4 times the weights and 1.4 times the text
---
The budget is the product of both, and both should grow alike. The square root of 2 is about 1.4. If the model will be used very often, put more of it into text.
:::

::: recap
- Work of training: about 6 x weights x tokens.
- For each budget there is a best size. A larger budget wants a larger model and more text.
- Chinchilla: about 20 tokens per weight, if only training costs count.
- Small models are trained hundreds of times past that, because they are cheap to use.
:::
