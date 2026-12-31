---
title: Where to swim from here
lead: "Five things to build, ten papers in a good order, and one hour a month that keeps you up to date without reading the news every day."
docs: Attention Is All You Need | https://arxiv.org/abs/1706.03762; OLMo 3 | https://arxiv.org/html/2512.13961; vLLM quickstart | https://raw.githubusercontent.com/vllm-project/vllm/v0.36.0/docs/getting_started/quickstart.md
---
::: strip
```fig h=262 alt="Three depths: prices and model names at the surface change every month, tools change every year, the ideas at the bottom stay."
path('M0 70C30 58 60 82 90 70S150 58 180 70S240 82 270 70S330 58 360 70', {c:'neg', sw:2.5});
t(180, 44, 'prices, model names, licences', {size:15, c:'pos'}); t(180, 24, 'change every month', {size:13.5, c:'soft'});
minnow(66, 112, .7); t(210, 116, 'tools and their settings', {size:15}); t(210, 136, 'change every year', {size:13.5, c:'soft'});
whale(120, 198, .72); t(276, 186, 'the ideas', {size:16, b:true, c:'neg'}); t(276, 206, 'stay', {size:13.5, c:'soft'});
```
Learn the deep things once. Look up the things at the surface each time you need them.

```fig h=262 alt="Three paths leave from where you are: look inside models, change models, run models."
const a = box(116, 196, 128, 46, 'you are here', {fill:'hot', b:true});
const p = box(8, 96, 104, 52, 'look inside', {sub:'parts 2, 3'}), q = box(128, 60, 104, 52, 'change', {sub:'parts 4, 5', c:'pos'}), r = box(248, 96, 104, 52, 'run', {sub:'parts 6, 7, 8', c:'neg'});
arrow([140, 192], [72, 152]); arrow([180, 192], [180, 116]); arrow([220, 192], [288, 152]); t(180, 32, 'choose one for the next three months', {size:14, c:'soft'});
```
Each path is a job that people are paid for. Nobody needs all three at once.
:::

## Build one thing, and finish it

Reading gives you words, building gives you judgement. Take the first one that you would really use.

| Project | Size | Uses |
|---|---|---|
| A test of 50 questions for something you know well, run on three open models | a weekend, no GPU | [your own test](@own-test) |
| A small model on your own computer that answers in one fixed form | a week | [the small project](@project-small) |
| Your own Minnow: another village, or 1,000 poems, from random numbers | a week, a processor is enough | [a whole training run](@train-minnow) |
| A little engine with streaming, a queue and a cache, for a real model | two or three weeks | [your engine](@project-engine) |
| A service for ten friends, with a limit, a test every hour and a bill | a month | [watching](@watch), [safety](@safe-serving) |

Write down what you measured, also when it failed. One page with honest numbers is worth more than a list of things you read.

## Ten papers, in this order

Do not read a paper from the first to the last word. Read the summary, look at the figures, and find the answer to **one question**. Then try to say it to a friend.

| Paper | The question to take with you |
|---|---|
| [Attention Is All You Need](https://arxiv.org/abs/1706.03762) (2017) | Which parts do you already know from Minnow, and which are different today? |
| [Training Compute-Optimal LLMs](https://arxiv.org/abs/2203.15556) (Chinchilla, 2022) | How should weights and data grow together? |
| [LoRA](https://arxiv.org/abs/2106.09685) (2021) | Why can a change of all weights be so thin? |
| [LIMA](https://arxiv.org/abs/2305.11206) (2023) | How far do 1,000 good examples go? |
| [QLoRA](https://arxiv.org/abs/2305.14314) (2023) | What stays in 4 bits, and what does not? |
| [PagedAttention](https://arxiv.org/abs/2309.06180) (vLLM, 2023) | Where was memory wasted before? |
| [Speculative decoding](https://arxiv.org/abs/2211.17192) (2022) | Why is the output exactly the same? |
| [DeepSeek-V3](https://arxiv.org/abs/2412.19437) (2024) | How do experts, a small cache and cheap numbers work together? |
| [DeepSeek-R1](https://arxiv.org/abs/2501.12948) (2025) | What can rewards teach that examples cannot? |
| [OLMo 3](https://arxiv.org/html/2512.13961) (2025) | What does a full recipe look like, with data, mistakes and price? |

The last one is long. It is also a rare case where you may see almost everything: weights, data and code are open.

## One hour a month

Facts in this field spoil like milk, and this course is no exception: its prices and model names were read on 31 December 2026. So give every fact in your notes a date and a shelf life.

```python run type
from datetime import date

today = date(2027, 4, 1)
notes = [("H100 at Nebius, $4.50 an hour", date(2026, 12, 31), 30),
         ("vLLM 0.36: leave memory use unset", date(2026, 12, 31), 90),
         ("DeepSeek V4.1 Flash has the MIT licence", date(2026, 12, 31), 90),
         ("weights = parameters x bytes", date(2026, 12, 31), 3650)]

for fact, read_on, days in notes:
    age = (today - read_on).days
    print("check again" if age > days else "still good ", f"{age:3} days  {fact}")
```

Then, once a month, with a cup of tea:

1. **Models** (20 minutes). Sort the [model list](https://huggingface.co/models) by date for the sizes you can run. Open two cards. Check the maker and the licence.
2. **Tools** (15 minutes). Read the release notes of the one engine and the one training library that you use. Only those.
3. **Prices** (10 minutes). Look up your GPU at two providers, and your model at two APIs. Do the [bill](@gpu-bill) again.
4. **Your test** (15 minutes). Run it on one new model. If the new one is not clearly better, stay where you are.

::: idea The four questions
For every new model, chip or trick: *What does it change, the weights, the memory, the bytes moved or the price? Who says so, and who measured it? Does it fit my job and my licence? What does my own test say?* You can now answer all four yourself.
:::

::: trap Always the newest
A new model every week feels like progress. But your test, your data and your users are worth more than a two-percent better score on somebody's board. Change when your own numbers say so.
:::

::: exercise Say it without the page
Close this page. Explain to someone, in five sentences, what happens from the moment you press Enter until the first word appears. Which part was hard to say?
---
One possible answer: The text is cut into tokens, and each token becomes a list of numbers. All tokens of the question go through the blocks together, where attention lets them look at each other. The keys and values are kept in the cache. The last list becomes one score for each token of the vocabulary, and the program picks one. From then on, the model reads only the newest token at each step, and memory speed decides how fast it writes. If one part was hard, go back to [reading and writing](@two-phases) or [the whole model](@whole-model).
:::

::: quiz A headline says: "New trick makes models ten times faster." What do you do first?
- [ ] Install it
- [ ] Ignore it, headlines are always wrong
- [x] Look for what was compared with what, on which machine and with how many users
---
Ten times faster than a slow method, for one user, can be no gain at all for your busy server. The comparison is the claim.
:::

::: recap
- Ideas stay, tools change, prices spoil. Give your facts a date.
- One finished project beats five begun ones.
- Read papers with one question.
- One hour a month, and your own test decides.
:::

You began with one sentence: a model gives every next piece of text a probability. Now you can open that model, change it, run it for others and say what it costs. The [questions for review](@review) will still be here in a month. Come back then, and see how much stayed.
