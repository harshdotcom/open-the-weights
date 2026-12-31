---
title: Weight files, safe and unsafe
lead: "You open a weight file byte by byte, then build a harmless file that runs its own code when it is loaded. After that you will always look at the ending of a file name."
docs: Safetensors | https://github.com/huggingface/safetensors; Python's warning about pickle | https://docs.python.org/3/library/pickle.html; Pickle scanning on the Hub | https://huggingface.co/docs/hub/security-pickle
---
::: strip
```fig h=250 alt="A safetensors file: eight bytes that give the length of the list, then the list of names, then only numbers."
t(180, 26, 'model.safetensors', {mono:true, b:true}); box(20, 48, 42, 70, '8\nbytes', {fill:'hot', size:13}); box(66, 48, 78, 70, 'list of\nnames', {fill:'sand', size:14}); box(148, 48, 192, 70, 'numbers, only numbers', {fill:'neg', size:15});
arrow([41, 122], [41, 158]); t(20, 178, 'how long\nis the list', {a:'start', size:13, c:'soft'}); arrow([106, 122], [140, 158]); t(110, 178, 'name, type,\nshape, place', {a:'start', size:13, c:'soft'}); t(270, 150, 'nothing here\ncan run', {c:'neg', b:true});
t(180, 236, 'a table of contents, then the book', {size:14, c:'soft'});
```
A safetensors file is a list and a long row of numbers. A program only reads it.

```fig h=250 alt="A pickle file is a list of instructions. One of them can say: run this."
t(180, 26, 'model.bin, model.pt', {mono:true, b:true});
[['make a list', 'card'], ['put 0.13 in it', 'card'], ['call this function', 'pos'], ['put 0.42 in it', 'card']].forEach(([s, f], i) => box(70, 46 + i * 42, 220, 34, s, {fill:f, mono:true, size:14}));
t(180, 236, 'your computer follows the steps', {size:14, c:'pos'});
```
A pickle file is a list of **instructions**. Loading it means obeying it.
:::

## Read one by hand

The `safetensors` format is so simple that you do not need a library. The first 8 bytes are a number: how long the list is. Then comes the list, written as JSON. The rest is weights.

```python run type
import json, struct

with open("minnow-base/model.safetensors", "rb") as f:
    size = struct.unpack("<Q", f.read(8))[0]      # 8 bytes, one whole number
    table = json.loads(f.read(size))
    name = "model.layers.0.self_attn.q_proj.weight"
    start, end = table[name]["data_offsets"]
    f.seek(8 + size + start)
    first = struct.unpack("<3f", f.read(12))      # three numbers of 4 bytes

print("the list takes", size, "bytes and names", len(table) - 1, "tables")
print(name, table[name]["dtype"], table[name]["shape"], end - start, "bytes")
print("first weights:", [round(v, 4) for v in first])
```

64 x 64 numbers of 4 bytes are 16,384 bytes. The list tells the program where each table begins, so it can fetch one table without reading the rest. That is how eight GPUs can each load only their own part of a huge model.

## Build a file that runs code

Python's own format for saving things is called **pickle**. PyTorch files that end in `.bin`, `.pt` or `.pth` use it inside. Python's manual gives a [clear warning](https://docs.python.org/3/library/pickle.html): the module "is not secure", and a bad file can run any code while it is being opened.

You can see it with a harmless example. The file below pretends to hold weights. It only prints a line.

```python run
import pickle

class Weights:
    def __reduce__(self):          # tells pickle how to rebuild this object
        return print, ("I ran, and you only opened a file.",)

with open("weights.pkl", "wb") as f:
    pickle.dump(Weights(), f)

with open("weights.pkl", "rb") as f:
    pickle.load(f)
```

Nobody called `print` after loading. The loading did it. In place of `print` a criminal would put something that reads your keys. PyTorch now refuses unknown instructions when it loads:

```python error=UnpicklingError
import torch

class Weights:
    def __reduce__(self):
        return print, ("I ran, and you only opened a file.",)

torch.save(Weights(), "weights.pt")
torch.load("weights.pt", weights_only=True)      # also the default today
```

It stopped before the line was printed. Leave that protection on. When an old tutorial tells you to write `weights_only=False`, look for the same model as safetensors.

Hugging Face [scans pickle files](https://huggingface.co/docs/hub/security-pickle) and marks suspicious ones, and says itself that this is not foolproof.

## GGUF: everything in one file

A folder with safetensors needs its companions: `config.json` for the shape and `tokenizer.json` for the words. **GGUF**, the format of llama.cpp and the apps built on it, packs all of that into one file. It usually holds weights in few bits, for laptops and phones.

```python run
import struct
from to_gguf import convert

convert("minnow-chat", "minnow.gguf")
with open("minnow.gguf", "rb") as f:
    mark, version, tables, facts = struct.unpack("<4sIQQ", f.read(24))
print("mark:", mark, " version:", version)
print("tables of weights:", tables, " facts about the model:", facts)
```

The facts are what the folder kept in other files: number of blocks, number of heads, the whole vocabulary. You will make and run such a file in [Make a GGUF file](@make-gguf).

| Ending | Runs code when opened? | Made for |
|---|---|---|
| `.safetensors` | no | Hugging Face, vLLM, SGLang, training |
| `.gguf` | no code, only data | llama.cpp, Ollama, LM Studio |
| `.bin` `.pt` `.pth` `.pkl` | **it can** | older PyTorch files |
| `.py` in the model folder | yes, if you allow it | models that the libraries do not know yet |

A big model comes in pieces, such as `model-00001-of-00014.safetensors`, with a small index file that says which table is in which piece. You need all of them.

::: trap "Safe format" is not "safe model"
Safetensors protects your **computer**. It says nothing about the **answers**. A model can be trained to behave badly, and the file is still a clean row of numbers. Where the model comes from still counts. More in [What can go wrong](@tuning-risks).
:::

::: exercise A damaged download
Your download stopped early. Write a few lines that find out, from the list at the front, how long the file should be, and compare it with the real length.
---
```python run
import json, os, struct

path = "minnow-base/model.safetensors"
with open(path, "rb") as f:
    size = struct.unpack("<Q", f.read(8))[0]
    table = json.loads(f.read(size))
last = max(t["data_offsets"][1] for n, t in table.items() if n != "__metadata__")
print("should be", 8 + size + last, "bytes, is", os.path.getsize(path))
```
The library makes this check too. To find changed bytes and not only missing ones, compare the checksum: `hf cache verify` does that for models from Hugging Face.
:::

::: quiz You find the model you want as `pytorch_model.bin` from an account you do not know. What now?
- [ ] Open it, because Hugging Face scans all files
- [x] Look for a safetensors version from the original maker
- [ ] Rename it to `.safetensors`
---
The scan helps, but it can miss things. Renaming changes nothing inside. Almost every current model has safetensors files from its maker.
:::

::: recap
- Safetensors: 8 bytes, a list in JSON, then numbers. It cannot run code.
- Pickle (`.bin`, `.pt`, `.pkl`) is a list of instructions. Opening one from a stranger is like running their program.
- GGUF is one file with weights, settings and vocabulary, for llama.cpp and its relatives.
- A safe file can still hold a bad model.
:::
