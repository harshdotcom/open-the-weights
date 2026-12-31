---
title: From adapter to finished model
lead: "After a LoRA run you hold a small file that is useless alone. Fold it into the weights, save a folder that every tool can open, and check that nothing changed on the way."
docs: TRL, PEFT integration | https://raw.githubusercontent.com/huggingface/trl/v1.21.0/docs/source/peft_integration.md; Model soups | https://arxiv.org/abs/2203.05482; Editing Models with Task Arithmetic | https://arxiv.org/abs/2212.04089
---
::: strip
```fig h=250 alt="Before merging the input goes through the frozen layer and through the thin tables A and B beside it. After merging there is one table W prime."
t(92, 24, 'two paths', {b:true}); t(280, 24, 'one table', {b:true});
box(20, 50, 80, 120, 'W', {fill:'neg', size:20, b:true}); t(114, 116, '+', {size:20}); box(130, 50, 16, 120, '', {fill:'pos'}); box(152, 50, 40, 16, '', {fill:'pos'}); t(138, 190, 'B', {size:14}); t(172, 84, 'A', {size:14});
arrow([200, 110], [232, 110], {c:'hot', sw:2.5});
box(240, 50, 80, 120, "W + BA", {fill:'hot', size:16, b:true});
t(92, 226, 'base + adapter', {size:14, c:'soft'}); t(280, 226, 'merged', {size:14, c:'soft'});
```
Merging does the sum B × A once and adds it to the frozen table. The result has the size of the base, and no extra step when it runs.

```fig h=250 alt="One base model with three small adapters beside it, against three merged copies of full size."
t(92, 24, 'keep them apart', {b:true}); t(272, 24, 'merge each', {b:true});
box(30, 44, 124, 90, 'base\n16 GB', {fill:'neg', size:16}); [0,1,2].forEach(i => box(30 + i * 44, 146, 36, 22, '', {fill:'pos'})); t(92, 192, '3 adapters,\n0.09 GB each', {size:13.5, c:'soft'});
[0,1,2].forEach(i => box(210, 44 + i * 46, 124, 38, '16 GB', {fill:'hot', size:14}));
t(272, 206, '3 whole models', {size:13.5, c:'soft'}); t(180, 238, 'an 8B model with rank 16, in 16-bit numbers', {size:13, c:'soft'});
```
One task: merge. Many tasks or customers: keep one base and swap the small files.
:::

## What the training left you

A [LoRA](@lora-idea) run saves only the thin tables. That file is small and points to a base model, which you need as well. For Qwen3-8B with rank 16 on all layers there are 43.6 million new numbers, 87 MB in 16-bit, beside 16.4 GB for the base.

Merging needs one line of maths: **W + B × A × (alpha / r)**. The new table has the same shape as the old one, so the model has exactly the form of the original. Every program that opens the base also opens your version.

```python run file=mine.py hl=17
import torch
from finetune import add_lora, ask, chat, merge_lora, train
from make_chat import SEEN, pairs
from minnow import load, save, tokenizer

tok = tokenizer()
torch.manual_seed(0)
m = add_lora(load(), ("q_proj", "k_proj", "v_proj", "o_proj",
                      "gate_proj", "up_proj", "down_proj"), r=4, alpha=8)
train(m, [chat(tok, q, a) for q, a in pairs(SEEN)], 200, 1e-3)

ids = torch.tensor([chat(tok, "What is the work of Zoya?")])
with torch.no_grad():
    apart = m(ids)
    size = lambda: sum(p.numel() for p in m.parameters())
    print(f"base + LoRA: {size():,} numbers")
    merge_lora(m)
    print(f"merged:      {size():,} numbers")
    print(f"largest difference in the scores: {(apart - m(ids)).abs().max():.5f}")
save(m, "minnow-mine")
print(ask(load("minnow-mine"), tok, "What is the work of Zoya?"))
```

The scores agree up to rounding, and the merged model is exactly as large as the base. The folder now holds a normal model.

## Open it with another program

The last check is always the same: open the saved folder with a **different** program from the one that made it. Here that is Hugging Face `transformers`, which knows nothing about our `minnow.py`.

```python run with=mine.py
import contextlib, io
import torch
with contextlib.redirect_stdout(io.StringIO()):
    import mine                                    # trains and saves again
from transformers import LlamaForCausalLM

theirs = LlamaForCausalLM.from_pretrained("minnow-mine").eval()
with torch.no_grad():
    a, b = mine.m(mine.ids), theirs(mine.ids).logits
print("same folder, two programs, difference:",
      f"{(a - b).abs().max():.5f}")
out = theirs.generate(mine.ids, max_new_tokens=12, do_sample=False,
                      pad_token_id=0)
print(mine.tok.decode(out[0, mine.ids.shape[1]:].tolist()))
```

With a real model and the PEFT library, the same work is four lines:

```python plain gpu
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B",
                                            dtype=torch.bfloat16)
model = PeftModel.from_pretrained(base, "my-adapter").merge_and_unload()
model.save_pretrained("my-model")
AutoTokenizer.from_pretrained("my-adapter").save_pretrained("my-model")
```

This needs memory for the whole base, but no GPU: a computer with enough ordinary memory can do it. The last line matters. The folder must hold the tokenizer and its [chat template](@data-format), or the server does not know how to write a conversation for your model. TRL saves both beside the adapter. If yours are not there, load them from the base.

::: trap Merging into the 4-bit base
After [QLoRA](@qlora) your program holds the base in 4 bits. Do not merge into that. Load the base again in 16 bits and merge there. Then make a 4-bit file from the merged model if you need one. Otherwise you round twice and lose a part of what you trained.
:::

## Merge, or keep it apart?

| | Merge | Keep the adapter |
|---|---|---|
| One task, one model | Yes | |
| Ten customers, ten styles | | Yes: [one server, many LoRAs](@serve-adapters) |
| For a [GGUF file](@make-gguf) or a laptop app | Yes, the simple way | |
| You want to switch it off to compare | | Yes |
| Sharing it | Large. The base's licence applies to the whole file | Small. People still need the base, under its own licence |

Always keep the adapter file and the name and version of the base, even after merging. From these you can build the merged model again, but you cannot take it apart.

## Mix two trained models

If two models were tuned from the **same base**, their weights fit together. You can add the changes of both. We train one Minnow on food and animals, a second one on work and colours, and then add a part of each change.

```python run
import torch
from corpus import questions
from finetune import chat, score, train
from make_chat import SEEN, pairs
from minnow import load, tokenizer

tok = tokenizer()
first = lambda p: " likes " in p[1] or " has " in p[1]    # food, animal

def tuned(keep):
    m = load()
    train(m, [chat(tok, *p) for p in pairs(SEEN) if keep(p)], 200, 5e-4)
    return m.state_dict()

base = load().state_dict()
a, b = tuned(first), tuned(lambda p: not first(p))
test = questions(SEEN[:10])
A, B = [p for p in test if first(p)], [p for p in test if not first(p)]

def show(name, weights):
    m = load()
    m.load_state_dict(weights)
    print(f"{name:12} food, animal {score(m, tok, A):4.0%}"
          f"   work, colour {score(m, tok, B):4.0%}")

show("model A", a)
show("model B", b)
for w in (0.5, 0.7, 1.0):
    show(f"base + {w}", {k: base[k] + w * (a[k] - base[k]) + w * (b[k] - base[k])
                         for k in base})
```

At 0.5 you have the plain average of A and B, and it can already do some of both. At 0.7 it does most of both, though **no** training ever showed it both kinds. With the full changes added, they disturb each other. The strength must be tried out, each time.

Averaging several tuned versions of one model is called a **model soup**. Many models on Hugging Face are merges, and their page says so: `base_model_relation: merge`. A merge can score high on a public test because one of its parts had seen that test, so [test it yourself](@own-test).

::: exercise Swap adapters without loading the base again
You have one base in memory and two sets of thin tables. Describe the steps to go from task 1 to task 2 when the first one is already merged into W.
---
Subtract the first change and add the second: W − B₁A₁ × s₁ + B₂A₂ × s₂. It works, but rounding errors grow with every swap. If you switch often, do not merge: keep W untouched and calculate the thin path (first A, then B) beside it. That costs a little time per token and swaps in an instant.
:::

::: quiz You merged your LoRA into Qwen3-8B and saved it in BF16. How large is the new folder?
- [ ] About 87 MB
- [x] About 16.4 GB
- [ ] About 32.8 GB
---
The change disappears into the existing tables. 8.19 billion weights × 2 bytes = 16.4 GB, the same as the base. Only the adapter alone is small.
:::

::: recap
- Merged weights = W + B × A × (alpha / r). Same shape, same size, same speed as the base.
- Save the tokenizer and chat template with it, then open the folder with another program.
- After QLoRA, merge into a 16-bit base, never into the 4-bit one.
- One task: merge. Many tasks: one base, many adapters.
:::
