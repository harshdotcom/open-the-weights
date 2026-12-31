---
title: Download and run your first one
lead: "Four commands bring a real model to your computer. The same code runs here on Minnow, so you can check each step before you spend the data."
docs: The hf command | https://huggingface.co/docs/huggingface_hub/guides/cli; SmolLM2-135M | https://huggingface.co/HuggingFaceTB/SmolLM2-135M; SmolLM3-3B | https://huggingface.co/HuggingFaceTB/SmolLM3-3B
---
::: strip
```fig h=270 alt="Three steps: look at the size, download once to a folder on the disk, then every program reads it from there."
const a = box(14, 24, 140, 56, 'Hugging Face', {b:true}), b = box(100, 116, 160, 62, 'your disk', {fill:'neg', b:true, sub:'one copy'}); arrow([84, 84], [140, 112]); t(84, 110, 'once', {a:'end', c:'hot', b:true}); 
[['transformers', 14], ['vLLM', 130], ['your script', 246]].forEach(([s, x], i) => { box(x, 216, 100, 36, s, {size:14}); arrow([140 + i * 40, 182], [x + 50, 212]); }); t(262, 48, 'then no\ninternet needed', {size:14, c:'soft'});
```
The file comes over the network once. After that it is read from the disk.

```fig h=270 alt="Download sizes: 0.27 GB, 1.8 GB, 6.2 GB and 19.3 GB as bars."
t(180, 28, 'how much you download, GB', {b:true});
bars(12, 52, [['SmolLM2-135M', .27, 'hot'], ['Qwen3.5-0.8B', 1.77, 'neg'], ['SmolLM3-3B', 6.17, 'neg'], ['Qwen3.5-9B', 19.3, 'neg']], {w:170, lw:112, rh:44, fmt:v => String(v)});
t(180, 252, 'begin with the yellow one', {size:14, c:'hot'});
```
Learn the steps on the smallest. If something fails, you have lost a minute and not an evening.
:::

## Look, then fetch

`hf` is the command of Hugging Face. It comes with the Python package `huggingface_hub`, which `transformers` installs for you. For public models you need no account.

```sh plain gpu
$ pip install torch transformers
$ hf download HuggingFaceTB/SmolLM2-135M --dry-run
$ hf download HuggingFaceTB/SmolLM2-135M
$ hf cache ls
```

The second line downloads nothing: it lists the files and the total size. Compare it with the free space on your disk. The sizes in this lesson were read on the makers' pages on 31 December 2026. The third fetches everything in the folder. Where a folder holds several copies of the weights, leave one out with a filter such as `--exclude "original/*"`, and look at the dry run again. Take care with `--include "*.safetensors"`: it brings the weights alone, without the settings and the tokenizer, and the model does not open. The last one shows what lies on your disk.

Files go to a hidden folder in your home, `~/.cache/huggingface/hub`, under a name such as `models--HuggingFaceTB--SmolLM2-135M`. Two useful choices:

- another disk: set `HF_HOME=/mnt/big/hf` before you start,
- a normal folder that you can copy: add `--local-dir smollm2`.

```python run vary
import shutil

need = {"SmolLM2-135M": 0.27, "SmolLM3-3B": 6.17, "Qwen3.5-9B": 19.3,
        "DeepSeek-V4.1-Flash": 510}
free = shutil.disk_usage(".").free / 1e9
print(f"free on this computer: {free:.0f} GB")
for name, size in need.items():
    print(f"{name:20} {size:7.2f} GB  {'ok' if size * 1.1 < free else 'NO ROOM'}")
```

On a phone connection of 20 megabits per second, 1 GB takes about 7 minutes. The 9B would take more than two hours. If the connection breaks, start the same command again: files that are complete are not fetched twice.

## Run it

This is the example from the [model's page](https://huggingface.co/HuggingFaceTB/SmolLM2-135M), for a computer without a graphics card:

```python plain gpu
from transformers import AutoModelForCausalLM, AutoTokenizer

checkpoint = "HuggingFaceTB/SmolLM2-135M"
tokenizer = AutoTokenizer.from_pretrained(checkpoint)
model = AutoModelForCausalLM.from_pretrained(checkpoint)

inputs = tokenizer.encode("Gravity is", return_tensors="pt")
outputs = model.generate(inputs)
print(tokenizer.decode(outputs[0]))
```

`from_pretrained` takes a name on Hugging Face **or a folder on your disk**. Our Minnow folder has the same form as a Llama model, so the same classes open it. This one really runs here, without internet:

```python run hl=10,12-14
import os
os.environ["HF_HUB_OFFLINE"] = "1"                  # never ask the internet
from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast
from transformers.utils import logging
logging.disable_progress_bar()

tok = PreTrainedTokenizerFast(tokenizer_file="tokenizer.json")
tok.chat_template = ("{% for m in messages %}<|user|>{{ m.content }}"
                     "{% endfor %}<|model|>")
model = AutoModelForCausalLM.from_pretrained("minnow-chat")

talk = [{"role": "user", "content": "What does Asha like to eat?"}]
x = tok.apply_chat_template(talk, return_tensors="pt", return_dict=True)
out = model.generate(**x, max_new_tokens=20, do_sample=False)
print("the model saw:", tok.decode(x["input_ids"][0]))
print("and added:    ", tok.decode(out[0][x["input_ids"].shape[1]:]))
print(f"{model.num_parameters():,} weights")
```

The **chat template** puts the marks around your question that the model saw in training. A downloaded chat model brings its own template, so you do not write it. Here we had to, because Minnow has none in its folder.

## Talk to a real chat model

SmolLM2-135M is a base model: it continues text. For answers you need a chat model, and the template. The code follows the page of [SmolLM3-3B](https://huggingface.co/HuggingFaceTB/SmolLM3-3B), 6.17 GB:

```python plain gpu
from transformers import AutoModelForCausalLM, AutoTokenizer

name = "HuggingFaceTB/SmolLM3-3B"
tokenizer = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name).to("cuda")   # or "cpu"

talk = [{"role": "user", "content": "Explain gravity in two sentences."}]
text = tokenizer.apply_chat_template(talk, tokenize=False,
                                     add_generation_prompt=True,
                                     enable_thinking=False)
x = tokenizer([text], return_tensors="pt").to(model.device)
out = model.generate(**x, max_new_tokens=200, do_sample=True,
                     temperature=0.6, top_p=0.95)
print(tokenizer.decode(out[0][x.input_ids.shape[1]:], skip_special_tokens=True))
```

If you only want to chat, an app is easier: `ollama run gemma4`, or LM Studio with its window. See [On your laptop](@laptop).

::: trap "It worked yesterday"
Makers change files after publishing: a repaired template, new settings. For anything that others depend on, fix the version. Take the long commit number from the Files page and give it as `revision="..."` in the code, or `--revision` in the command. Then you load the same bytes next year, as long as the maker leaves them online or you keep your copy.
:::

::: note
Some models are **gated**: you must sign in and accept the maker's terms on the page before you can download. Read what you accept. Then `hf auth login` signs your computer in and saves a key there, called a token. It is like a password: never put it into your code or on GitHub.
:::

::: exercise Work without internet
You want to show a model on a train. What do you do at home, and what do you set on the train?
---
At home: download the model and run your script once, so that every file is there. On the train: set `HF_HUB_OFFLINE=1`, as in the example above. The library then reads only from the disk and does not wait for a network that is not there.
:::

::: quiz You call `from_pretrained` for the same model a second time. What happens?
- [ ] All files are downloaded again
- [x] The files are read from the folder on your disk
- [ ] The model stays in memory from the first time
---
The download is kept. Loading from disk to memory happens each time the program starts. To free the space, use `hf cache rm model/HuggingFaceTB/SmolLM2-135M`.
:::

::: recap
- `--dry-run` shows the size, `hf download` fetches, `hf cache ls` shows what you have, `hf cache rm` clears it.
- `from_pretrained` accepts a name or a folder.
- Base models continue text. Chat models need their chat template.
- Fix the `revision` for real work, and use offline mode when the files are there.
:::
