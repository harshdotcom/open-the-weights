---
title: When the square gets too big
lead: "Plain attention compares every token with every earlier one. Newer models replace part of it with windows, running summaries and look-up tables. You learn to tell them apart."
docs: "Mamba | https://arxiv.org/abs/2312.00752; DiffusionGemma model card | https://huggingface.co/google/diffusiongemma-26B-A4B-it; Nemotron-H settings in transformers | https://github.com/huggingface/transformers/blob/main/src/transformers/models/nemotron_h/configuration_nemotron_h.py"
---
::: strip
```fig h=280 alt="Plain attention: a full triangle. Each token looks at all earlier ones."
t(180, 24, 'look at everything', {b:true});
grid(78, 40, range(12, i => range(12, j => j <= i ? .8 : null)), {cell:17, max:1}); t(180, 268, 'work and memory keep growing', {size:14, c:'soft'});
```
Plain attention. A text of a million tokens means a triangle with a side of a million.

```fig h=280 alt="Sliding window: a band along the diagonal. Each token looks at the last four only."
t(180, 24, 'look at the last few', {b:true});
grid(78, 40, range(12, i => range(12, j => j <= i ? (i - j < 4 ? .8 : .03) : null)), {cell:17, max:1}); t(180, 268, 'the memory stops growing', {size:14, c:'soft'});
```
A sliding window. Everything older falls out of sight for this layer.

```fig h=280 alt="A running summary: one square of fixed size is updated by every new token."
t(180, 24, 'keep one summary', {b:true});
range(4).forEach(i => { const x = 40 + i * 78; box(x, 60, 46, 28, ['Asha', 'gave', 'Ravi', 'rice'][i], {fill:'sand', size:14}); grid(x - 1, 140, range(4, a => range(4, b => Math.sin(a * 3 + b * 5 + i * 1.7) * (.35 + i * .18))), {cell:12, max:1}); arrow([x + 23, 92], [x + 23, 134], {}); if (i < 3) arrow([x + 51, 164], [x + 73, 164], {}); });
t(180, 220, 'always the same size', {size:14, c:'neg'}); t(180, 268, 'nothing old is kept word for word', {size:14, c:'soft'});
```
A state. Each token changes a table of fixed size, and the token itself is then forgotten.
:::

## Two costs that grow

Everything so far had the shape of a Llama model. It works, but on long texts two things hurt: the number of comparisons grows with the square of the length, and the notes (keys and values) grow with every token. Most new shapes attack one or both of these.

## Window: forget what is far away

With a **sliding window** a layer looks only at the last few hundred or thousand tokens. Its notes never grow beyond that. How much does Minnow need? Its file is one page of Python, so change one line of it: hide everything older than the window.

```python run hl=8-9
from corpus import stories
import torch

source = open("minnow.py").read()
old = "torch.ones(T, k.shape[2], dtype=torch.bool).triu(past + 1)"

def minnow_with(window):
    new = (f"torch.ones(T, k.shape[2], dtype=torch.bool); "
           f"future = future.triu(past + 1) | future.tril(past - {window})")
    code = {"__name__": "narrow", "__file__": "minnow.py"}
    exec(source.replace(old, new), code)
    return code["load"](), code["tokenizer"]()

for window in (1, 2, 4, 8, 16, 32, 128):
    m, tok = minnow_with(window)
    total = n = 0
    with torch.no_grad():
        for s in stories(40, 99):
            ids = [0] + tok.encode(s).ids
            p = m(torch.tensor([ids]))[0, :-1].softmax(-1)
            total += p.gather(-1, torch.tensor(ids[1:])[:, None]).sum().item()
            n += len(ids) - 1
    print(f"window {window:3}: chance of the right token {total / n:.2f}")
```

A window of 32 tokens is nearly as good as no window here, because the stories are short. And news can travel further than one window: block 1 brings it 32 tokens ahead, block 2 again.

But if a detail stands far back, it can be lost. So makers mix. Gemma 4 has windowed layers and full layers in one model. The settings of the 31B name a window of 1,024 tokens, and the library's default pattern is five windowed layers, then one full.

## State: keep a summary

What if a layer kept no notes at all, only a summary of fixed size? Leave out the softmax, and the sum of attention can be done in another order. Instead of comparing the query with every key, first add up what all keys and values say together.

```python run
import torch

torch.manual_seed(0)
Q, K, V = [torch.randn(1000, 16) for _ in range(3)]

notes = Q[-1] @ K.T @ V                      # compare with 1,000 tokens
state = torch.zeros(16, 16)
for k, v in zip(K, V):                       # one small update per token
    state += k[:, None] * v
print("same result:", torch.allclose(notes, Q[-1] @ state, atol=1e-2))
print("kept:", K.numel() + V.numel(), "numbers, or", state.numel())
```

The same result from 256 numbers instead of 32,000, and the 256 never become more. This is the idea of **linear attention**. **State space models** such as **Mamba** also keep a state of fixed size, and learn what to write into it and what to let fade. The Mamba paper reports work that grows in step with the length, not with its square.

The price: a summary can't hold everything word for word. Finding one exact phone number in a long text is what plain attention does well and a summary does badly. So here too the answer is a mixture, called a **hybrid**. NVIDIA's Nemotron 3 line has settings that list for each layer whether it is a linear (Mamba), a full attention, or an expert layer. In the transformers code for Qwen4 the default is three linear layers, then one with attention.

## Look-up tables beside the network

Some facts are only about which words stand together. "Neel" is followed by "pur". Must a large network work that out each time? The newest Qwen and DeepSeek models of December 2026 have a huge table for this instead. In the library's code for Qwen4, the last two or three tokens together are the address, and the rows found there are fed into the token's numbers.

This table counts as weights and needs memory, but almost no calculation, since a token reads a few rows and leaves the rest alone. Qwen4-35B-A3B has 20 billion numbers in such a table, beside 35 billion in the network. The card of DeepSeek-V4.1-Flash names 196 billion for its "Engram" memory, beside 552 billion (read on 31 December 2026).

## Writing a whole block at once

All models so far write from left to right. A **text diffusion** model starts with a block of random tokens and improves the whole block several times.

::: steps A block becomes clear
```fig h=170 alt="Step 1: eight random tokens."
t(180, 28, 'start: noise', {b:true}); tokens(16, 50, ['lamp', 'the', 'red', 'goat'], {size:16}); tokens(16, 96, ['of', 'soup', 'was', 'blue'], {size:16});
```
Eight places, filled at random.

```fig h=170 alt="Step 2: four tokens fit already."
t(180, 28, 'after some passes', {b:true}); tokens(16, 50, ['Asha', 'the', 'red', 'to'], {hl:[0, 3], size:16}); tokens(16, 96, ['the', 'soup', 'was', '.'], {hl:[0, 3], size:16});
```
Every pass looks at the whole block in both directions. Places it is sure of settle first.

```fig h=170 alt="Step 3: the sentence is complete."
t(180, 28, 'done', {b:true}); tokens(16, 50, ['Asha', 'went', 'back', 'to'], {hl:[0, 1, 2, 3], size:16}); tokens(16, 96, ['the', 'old', 'well', '.'], {hl:[0, 1, 2, 3], size:16});
```
The block is finished, and the next one begins after it. (A drawing of the idea, not a real run.)
:::

DiffusionGemma, from Google, works this way. Its card recommends at most 48 passes for a block, and in the library's default settings a block has 256 tokens. The maker claims more than 1,100 tokens per second for each user on an H100 with FP8, when only a few are served at once. It is a claim on a card, not an independent test.

::: trap Judging a model by its shape
A new shape is a promise about cost, not about quality. A hybrid can be better or worse than a plain model of the same size, depending on its training. Look at the shape to learn what memory it needs and which programs can run it. New shapes often need the newest version of a server, and sometimes the old speed tricks don't work yet.
:::

## What stays the same

Tokens go in, scores come out. Embedding tables, norms, the road that is only added to, feed-forward layers or experts: most of it is there in every one of these models. They are files of weights, changed by the same training. The largest change is usually in the box called attention. If you understood Minnow, you can read the rest as a list of differences.

::: exercise How much does the pattern save?
A model has 60 layers. In a text of 100,000 tokens, plain layers keep notes for all of them, windowed layers for the last 1,024. Compare 60 plain layers with 50 windowed and 10 plain.
---
```python run
plain = 60 * 100_000
mixed = 10 * 100_000 + 50 * 1024
print(f"{plain:,} and {mixed:,} notes: {plain / mixed:.1f} times less")
```
Nearly all of what is left belongs to the ten plain layers.
:::

::: quiz A layer keeps a state of fixed size instead of notes for each token. What is it likely to do badly?
- [ ] Reading a very long text with little memory
- [x] Repeating a long number exactly as it stood 50,000 tokens ago
- [ ] Keeping the general topic of a text
---
A fixed number of cells can't hold every detail of a growing text. This is why most makers keep a few layers with full attention.
:::

::: recap
- Windows cut off what is far away. States keep a summary. Hybrids mix them with a few full layers.
- Look-up tables add memory, but hardly any work.
- Diffusion models improve a whole block instead of writing token by token.
- Embedding, norms, road, feed-forward and scores stay mostly the same.
:::
