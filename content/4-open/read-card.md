---
title: Read a model page in five minutes
lead: "Every model on Hugging Face has a page that its maker wrote. You learn where the hard facts stand, which parts are advertising, and what should make you walk away."
docs: Model cards | https://huggingface.co/docs/hub/model-cards; Qwen3.5-9B, the page we read here | https://huggingface.co/Qwen/Qwen3.5-9B
---
::: strip
```fig h=290 alt="A model page with four marked places: the owner, the labels, the Files tab and the parent model."
box(14, 14, 214, 262, ''); t(28, 42, 'neelpur/', {a:'start', mono:true, c:'hot', b:true}); t(104, 42, 'minnow-chat', {a:'start', mono:true});
box(28, 58, 92, 26, 'other', {size:13, fill:'neg'}); box(128, 58, 88, 26, 'safetensors', {size:13});
t(28, 114, 'Card', {a:'start', c:'soft', size:14}); t(76, 114, 'Files', {a:'start', b:true, c:'hot', size:14}); line(28, 124, 214, 124);
[186, 160, 178, 140].forEach((w, i) => line(28, 146 + i * 17, 28 + w, 146 + i * 17, {c:'soft', op:.4, sw:4})); box(28, 220, 186, 42, 'base model:\nminnow-base', {size:13});
t(242, 42, '1  who', {a:'start', b:true}); t(242, 76, '2  may I', {a:'start', b:true}); t(242, 114, '3  what is\n    in it', {a:'start', b:true}); t(242, 246, '4  where\n    from', {a:'start', b:true});
```
Four places hold facts. The text between them holds what the maker wants you to think.

```fig h=290 alt="A family tree: one base model has four kinds of children, finetune, adapter, quantized and merge."
const b = box(100, 14, 160, 44, 'base model', {fill:'neg', b:true});
[['finetune', 'trained further,\na whole new file'], ['adapter', 'a small add-on,\nneeds the base'], ['quantized', 'same model,\nfewer bits'], ['merge', 'mixed from\ntwo or more']].forEach(([n, s], i) => { const x = i % 2 ? 188 : 14, y = i < 2 ? 98 : 196; box(x, y, 158, 78, n, {b:true, sub:s, c:i === 2 ? 'neg' : 'pos'}); });
path('M180 58V235', {c:'soft'}); [137, 235].forEach(y => line(172, y, 188, y, {c:'soft'}));
```
Thousands of pages are children of a few originals. The page tells you which kind of child it is.
:::

## The label at the top of the file

The page is a text file called `README.md` in the model's folder. It begins with a few lines between two `---` marks. The site reads these lines for its search filters, and you can read them too ([Hugging Face's guide](https://huggingface.co/docs/hub/model-cards)).

Here is such a file as it could look for our own fine-tuned Minnow (we made up the licence for this example), read by a small program that asks the questions you should ask.

```python run
import yaml

card = """---
language: [en]
license: other
license_name: classroom-use
base_model: minnow-base
base_model_relation: finetune
datasets: [neelpur-questions]
pipeline_tag: text-generation
---
# minnow-chat
Answers short questions about the people of Neelpur.
"""

facts = yaml.safe_load(card.split("---")[1])
for key in ("license", "base_model", "base_model_relation", "datasets", "language"):
    print(f"{key:20}", facts.get(key, "MISSING"))
if facts["license"] == "other" and "license_link" not in facts:
    print("-> own licence, but no link to its text: find the LICENSE file")
```

`license: other` means a licence that is not on the site's list, usually one that the maker wrote. Then `license_name` and `license_link` should follow. `base_model_relation` is one of four words: **finetune**, **adapter**, **quantized** or **merge**.

## A walk through a real page

We read the page of [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) on 31 December 2026 (a copy from the day before). Go in this order, on any page:

1. **Owner.** The part before the slash is `Qwen`, the maker's own account. Look for the small Verified badge on the page of the owner. A name like `Qwen3.5-9B` under another owner is a copy or a child.
2. **Licence.** `apache-2.0`. Good for nearly everything, as you saw in [What a licence lets you do](@licences).
3. **Size.** The name says 9B, the site counts 10B. The number type is BF16. So expect about 20 GB, and the Files page says 19.3 GB.
4. **What goes in.** "Image-Text-to-Text": it reads pictures and text, and it writes text.
5. **How to use it.** Long reasoning is **on** by default, and the page shows how to switch it off. It gives different settings for the two cases: temperature 1.0 with reasoning, 0.7 without. If you copy a setting from another model, you get worse answers and blame the model.
6. **Limits.** This page has no chapter about limits. Compare Microsoft's [Phi-4-mini](https://huggingface.co/microsoft/Phi-4-mini-instruct), which says openly that it is too small to hold many facts. A missing chapter is not a crime, but it means you must find the limits yourself.
7. **Scores.** They are the maker's own. Take them as a claim and look at [independent boards](@leaderboards).

## The Files page

Open the tab "Files" before you download. It shows what you will really get.

| Look for | Good | Think again |
|---|---|---|
| Kind of weight files | `.safetensors` or `.gguf` | `.bin`, `.pt`, `.pkl`: they [can run code](@file-formats) |
| Python files | none, the libraries know the model | `modeling_xyz.py`: it asks you to run the maker's code |
| Total size | fits your disk and your memory | the folder holds several copies: gpt-oss-120b is 196 GB in all, 65 GB of it is needed |
| `config.json` | there, and you can [read it](@read-config) | missing |
| `LICENSE` | there | only a word in the header |
| Last change | you note the version | changed last week, and you had tested the older one |

::: trap The option that trusts everything
Some pages tell you to add `trust_remote_code=True`. That runs Python files from the model's folder on your computer. Even serious makers ask for it: the page of [Sarvam-105B](https://huggingface.co/sarvamai/sarvam-105b) did when we read it. Do it only for a maker you trust, on a machine without private files, and fix the version with `revision=`, so that nobody can change the code later.
:::

## Red flags

- The owner is unknown, and the name borrows a famous one.
- Words like "uncensored", "abliterated" or "distilled" in the name: often someone other than the maker changed the model.
- No base model is named, although the text says "based on".
- The licence is freer than the licence of the parent.
- A perfect score with no word about how it was measured.
- A new account, few downloads, and a request to run a script.

One flag is a reason to look again. Two are a reason to choose another model. The large families have clean originals for almost every need.

::: exercise Read this header
```yaml
license: apache-2.0
base_model: meta-llama/Llama-3.2-3B
base_model_relation: adapter
```
What do you have to download, and which licence counts?
---
An adapter is only a small add-on, so you need the base model too: two downloads. The base is a Llama model, which has its own licence. "apache-2.0" can only speak for the add-on. For the two together you must follow the Llama licence. Adapters are the subject of [LoRA](@lora-idea).
:::

::: quiz A page has the relation "quantized". What do you know?
- [ ] It was trained again on new data
- [x] It is an existing model with its numbers stored in fewer bits
- [ ] It is faster and better than the original
---
As a rule nothing new was learned. It needs less memory, and it can be a little worse. Who made this version matters: prefer the maker of the original, or a group you know.
:::

::: recap
- Four hard facts: owner, licence, files, parent.
- The header of `README.md` holds them in a form that a program can read.
- Copy the settings for temperature and reasoning from the page of the exact model.
- Scores on the page are claims. Unknown owners, code to run and missing parents are red flags.
:::
