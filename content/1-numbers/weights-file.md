---
title: Open the file
lead: "The program that runs a model is short. What the model knows is in one file of plain numbers, and you can read every one of them."
docs: safetensors, format and library | https://github.com/huggingface/safetensors; SmolLM2-135M | https://huggingface.co/HuggingFaceTB/SmolLM2-135M
---
::: strip
```fig h=250 alt="A piece of a real weight table of Minnow, nine rows and sixteen columns of warm and cold cells."
t(180, 24, 'inside model.safetensors', {b:true});
grid(36, 38, R.weights.q_proj_1.slice(0, 9), {cw:18, ch:18});
t(180, 224, '144 of the 217,664 numbers', {size:14, c:'soft'});
```
These are real weights of Minnow. Warm is above zero, cold is below. This is all there is: numbers in tables.

```fig h=250 alt="To scale: the program of 6.4 kilobytes is a thin line beside the file of weights with 875 kilobytes."
t(180, 24, 'Minnow on disk, to scale', {b:true});
bars(10, 46, [['minnow.py', 6.4, 'sand'], ['weights', 874.6, 'neg']], {w:150, lw:100, rh:52, fmt:v => (v < 100 ? v.toFixed(1) : v.toFixed(0)) + ' KB'});
t(180, 186, 'the program says how to calculate', {size:14, c:'sand'}); t(180, 210, 'the file says with which numbers', {size:14, c:'neg'});
```
The program is short and the same for many models. The file is the model.
:::

## Names, shapes, numbers

A **weight**, also called a **parameter**, is one number that was set by training. Weights live in tables, and each table has a name and a shape. The file format is called `safetensors`: first a list of names, then the numbers, one after the other.

```python run type
from safetensors import safe_open

with safe_open("minnow-base/model.safetensors", "pt") as f:
    names = list(f.keys())
    for name in names[:6]:
        shape = f.get_slice(name).get_shape()
        print(f"{name:46} {shape}")
    total = sum(f.get_tensor(n).numel() for n in names)
    first = f.get_tensor("model.embed_tokens.weight")[0, :5]

print("tables:", len(names), " weights:", f"{total:,}")
print("the first five:", [round(x, 3) for x in first.tolist()])
```

The names tell you the place of each table in the model. `layers.0` is the first of four equal blocks. Do not try to read meaning into a single number: nobody chose it, and alone it says nothing.

## The size of any model in one sum

Minnow stores each weight as a 32-bit number, and 32 bits are 4 bytes.

::: hand How large is the file?
217,664 weights, 4 bytes each. How many bytes? Then the same for SmolLM2-135M, a small open model with 135 million weights, stored with 2 bytes each.
---
Minnow: 217,664 x 4 = 870,656 bytes, about 871 KB.

SmolLM2-135M: 135 million x 2 = 270 million bytes, about 270 MB. The [file on Hugging Face](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) has 269 MB (read on 31 December 2026).
:::

```sh run
$ wc -c minnow-base/model.safetensors
$ wc -l minnow.py
```

The file is 3,928 bytes larger than our sum. That is the list of names and shapes at its beginning.

::: idea Weights x bytes per weight
The size of a model file is the number of weights times the bytes for each one. With 2 bytes, a model of 8 billion weights needs 16 GB. You will use this sum for downloads, for memory, and for choosing a GPU.
:::

## The numbers are the knowledge

Where does it say that Zoya is a doctor? There is no such line in the file. Minnow read 40,000 stories in training, and keeps them as small changes spread over many numbers.

::: predict Keep every number, but mix up their places inside each table. What is left?
```python run
import torch
from minnow import load, tokenizer, say

torch.manual_seed(0)
m, tok = load(), tokenizer()
print("before:", say(m, tok, "Zoya is a", 12))
with torch.no_grad():
    for p in m.parameters():
        p.copy_(p.flatten()[torch.randperm(p.numel())].view_as(p))
print("after: ", say(m, tok, "Zoya is a", 12))
```
---
Nothing is left. The same 217,664 numbers are there, so the file has the same size, but the knowledge was in **which number stands where**.
:::

The stories themselves would need far more room than the weights.

```python run
import os
from corpus import stories

text = sum(len(s) for s in stories(40000))
file = os.path.getsize("minnow-base/model.safetensors")
print(f"stories {text / 1e6:.1f} MB, model {file / 1e6:.2f} MB")
print(f"the text is {text / file:.1f} times larger")
```

::: trap One file is not enough
A model comes as a folder. `config.json` says how many blocks and how wide, and `tokenizer.json` says how text is cut into numbers. With the wrong one of these, the right weights give nonsense or an error. When you copy a model, copy the whole folder.
:::

::: exercise Change one number and save
Load Minnow, add 1 to a single weight, and compare the scores before and after. Is the model broken?
---
```python run
import torch
from minnow import load, tokenizer

m, tok = load(), tokenizer()
ids = torch.tensor([tok.encode("Zoya is a").ids])
with torch.no_grad():
    old = m(ids)[0, -1].softmax(-1)
    m.model.layers[0].mlp.up_proj.weight[0, 0] += 1
    new = m(ids)[0, -1].softmax(-1)
best = int(old.argmax())
print("best token:", repr(tok.decode([best])))
print(f"before {old[best]:.4f}, after {new[best]:.4f}")
```
The scores move a little and the answer stays. Knowledge is spread over many weights, so one of them is rarely important. In [part 5](@edit-by-hand) you change weights by hand with a purpose.
:::

::: quiz A model has 3 billion weights, stored with 2 bytes each. How large is the download?
- [ ] About 3 GB
- [x] About 6 GB
- [ ] It depends on how many texts it was trained on
---
3 billion x 2 bytes = 6 billion bytes = 6 GB. The amount of training text does not change the size of the file, only the values in it.
:::

::: recap
- A model is a file of tables. Each has a name, a shape and plain numbers.
- File size = number of weights x bytes per weight.
- No single number holds a fact. The knowledge is in all of them, each in its place.
:::
