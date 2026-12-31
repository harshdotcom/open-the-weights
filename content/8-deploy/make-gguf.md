---
title: From your weights to one GGUF file
lead: "Turn the folder of your own fine-tuned model into a single file, shrink it to a quarter, and let llama.cpp run it with the same answers."
docs: llama.cpp, convert and quantise | https://raw.githubusercontent.com/ggml-org/llama.cpp/master/tools/quantize/README.md; GGUF Python package | https://raw.githubusercontent.com/ggml-org/llama.cpp/master/gguf-py/README.md
---
::: strip
```fig h=250 alt="A folder with weights, configuration and tokenizer becomes one GGUF file that llama.cpp, Ollama and LM Studio can open."
const y = [46, 96, 146], N = ['weights', 'config', 'tokenizer']; N.forEach((s, i) => box(18, y[i], 104, 36, s, {size:14.5, fill:i ? 'card' : 'neg'}));
t(70, 30, 'a folder', {c:'soft', size:14}); const g = box(200, 60, 120, 108, 'one file', {fill:'hot', b:true, sub:'.gguf'}); y.forEach((v, i) => arrow([124, v + 18], [196, 84 + i * 30], {c:'soft'}));
t(180, 214, 'llama.cpp, Ollama and LM Studio\nopen it without anything else', {size:14, c:'soft'});
```
A GGUF file carries everything: the numbers, the shape of the model and the tokenizer.

```fig h=250 alt="The size of Minnow in GGUF: 885 KB with 32 bits, 451 with 16, 289 with 8 and 220 with 4."
t(180, 26, 'Minnow in GGUF', {b:true});
bars(14, 46, [['F32', 885, 'neg'], ['F16', 451, 'neg'], ['Q8_0', 289, 'neg'], ['Q4_0', 220, 'hot']], {lw:62, w:200, rh:38, fmt:v => v + ' KB', mono:true});
t(180, 226, '120 of 120 answers stay right\nin every one of them', {size:14, c:'soft'});
```
Fewer bits, smaller file. Minnow still answers the 120 questions it was taught word for word.
:::

## Why convert at all

After [fine-tuning](@merge-export) you have a folder: `model.safetensors`, `config.json` and a tokenizer. Python programs and vLLM read that folder. The programs for [laptops](@laptop) want one GGUF file.

Converting is not training. No number is learned. Each table is copied under a new name, and the settings are written in front. In the query and key tables the rows also change places, because llama.cpp keeps the pairs that carry the [position](@positions) in another order. We left this step out once to see: only 2 of the 120 answers below were still right.

For Minnow the course has a small converter, `to_gguf.py`. Its list of names is most of the work:

```python plain
NAMES = {"self_attn.q_proj": "attn_q", "self_attn.k_proj": "attn_k",
         "mlp.gate_proj": "ffn_gate", "mlp.down_proj": "ffn_down", ...}
```

Run it on the tuned model, and look inside the result:

```python run
import to_gguf
from gguf import GGUFReader

to_gguf.convert("minnow-chat", "minnow.gguf")
file = GGUFReader("minnow.gguf")

for key in ("general.architecture", "llama.block_count",
            "llama.embedding_length", "llama.attention.head_count_kv"):
    print(f"{key:32} {file.fields[key].contents()}")
print("pieces in the tokenizer:",
      len(file.fields["tokenizer.ggml.tokens"].contents()))
for t in file.tensors[1:4]:
    print(f"{t.name:20} {t.tensor_type.name}  {t.n_elements:6} numbers")
```

`general.architecture` is `llama`. That one word tells llama.cpp which code to run for these tables. It has never heard of Minnow, but Minnow [has the parts of a Llama](@whole-model), so that is enough.

## Run it without PyTorch

llama.cpp is written in C++. The package `llama-cpp-python` lets you call it from Python. Compare its answers with those of the original:

```python run type
import os
os.dup2(os.open(os.devnull, os.O_WRONLY), 2)     # hide the log of the C++ part
import to_gguf
from llama_cpp import Llama
from finetune import ask, chat
from minnow import load, tokenizer

to_gguf.convert("minnow-chat", "minnow.gguf")
llm = Llama("minnow.gguf", n_ctx=128, n_threads=1, n_threads_batch=1,
            verbose=False)
tok, original = tokenizer(), load("minnow-chat")

for q in ("What is the work of Zoya?", "Which colour does Kabir wear?"):
    r = llm.create_completion(chat(tok, q), max_tokens=20, temperature=0)
    print("llama.cpp:", r["choices"][0]["text"].strip())
    print("PyTorch:  ", ask(original, tok, q))
llm.close()
```

The same words from two programs that share no code. If a conversion goes wrong, you see it here: the text turns into nonsense, or the answers are a little worse than before. Always compare the two on a few questions before you delete the folder.

## Fewer bits

The second step is quantising, which you did by hand in [fewer bits](@fewer-bits). llama.cpp has it built in. Now ask all 120 questions about the thirty people that `minnow-chat` was taught:

```python run
import os
os.dup2(os.open(os.devnull, os.O_WRONLY), 2)
import llama_cpp, to_gguf
from corpus import questions
from finetune import chat
from make_chat import SEEN
from minnow import tokenizer

tok = tokenizer()
to_gguf.convert("minnow-chat", "F32.gguf")

def shrink(kind):
    how = llama_cpp.llama_model_quantize_default_params()
    how.ftype = getattr(llama_cpp, "LLAMA_FTYPE_MOSTLY_" + kind)
    how.nthread = 1
    llama_cpp.llama_model_quantize(b"F32.gguf", f"{kind}.gguf".encode(), how)

def right(file):
    llm = llama_cpp.Llama(file, n_ctx=128, n_threads=1, n_threads_batch=1,
                          verbose=False)
    n = 0
    for q, a in questions(SEEN):
        r = llm.create_completion(chat(tok, q), max_tokens=20, temperature=0)
        n += r["choices"][0]["text"].strip() == a
    llm.close()
    return n

for kind in ("F32", "F16", "Q8_0", "Q4_0"):
    if kind != "F32": shrink(kind)
    size = os.path.getsize(kind + ".gguf") / 1000
    print(f"{kind:5} {size:4.0f} KB   {right(kind + '.gguf')} of 120 right")
```

From 885 to 220 KB, and not one answer changed. Do not expect that from a real model with hard questions. llama.cpp measured Llama-3-8B: at 8 bits it hardly gets worse, at `Q4_K_M` a little, at 2 bits clearly.

::: predict Four bits are an eighth of 32. Why is the file a quarter as large, and not an eighth?
```python run
import os
os.dup2(os.open(os.devnull, os.O_WRONLY), 2)
from collections import Counter
import llama_cpp, to_gguf
from gguf import GGUFReader

to_gguf.convert("minnow-chat", "F32.gguf")
how = llama_cpp.llama_model_quantize_default_params()
how.ftype, how.nthread = llama_cpp.LLAMA_FTYPE_MOSTLY_Q4_0, 1
llama_cpp.llama_model_quantize(b"F32.gguf", b"Q4_0.gguf", how)

size = Counter()
for t in GGUFReader("Q4_0.gguf").tensors:
    size[t.tensor_type.name] += int(t.n_bytes)
for kind, n in size.most_common():
    print(f"{kind:5} {n / 1000:6.1f} KB")
```
---
Not every table went to 4 bits. The formats work on blocks of 32 numbers, and the rows of `down_proj` have 176, which 32 does not divide. So llama.cpp keeps those four tables in 16 bits. The table of tokens gets 8 bits, and the norms stay in 32. Also, 4 bits are really 4.5, because each block has its own scale. And about 15 KB of the 220 are the tokenizer and the settings. In a real model the rows are longer and fit, so its file comes closer to the promised size.
:::

## The same for a real model

For a model from Hugging Face you do not write a converter. llama.cpp brings one that knows many families. These are the commands of its own page:

```sh plain gpu
$ python convert_hf_to_gguf.py --outfile gemma-4-E2B-it-bf16.gguf \
    --outtype bf16 --remote google/gemma-4-E2B-it
$ ./build/bin/llama-quantize gemma-4-E2B-it-bf16.gguf \
    gemma-4-E2B-it-Q4_K_M.gguf Q4_K_M
```

For your own tuned folder, write its path in place of `--remote ...`. Merge a [LoRA](@lora-idea) into the weights first. Then `llama cli -m your-file.gguf` starts a chat.

::: trap Quantising what is already quantised
From `Q4_K_M` you cannot go back to 16 bits: the lost digits stay lost, only the file grows. Keep the 16-bit version of your own model, and make every smaller file from it.
:::

::: exercise What does it say about Dev?
`minnow-chat` was never asked about Dev while it was tuned. Ask the GGUF file which animal Dev has. The right answer is a black crow. Is a wrong answer the fault of the conversion?
---
```python run
import os
os.dup2(os.open(os.devnull, os.O_WRONLY), 2)
import to_gguf
from llama_cpp import Llama
from finetune import ask, chat
from minnow import load, tokenizer

tok, q = tokenizer(), "Which animal does Dev have?"
to_gguf.convert("minnow-chat", "minnow.gguf")
llm = Llama("minnow.gguf", n_ctx=128, n_threads=1, n_threads_batch=1,
            verbose=False)
r = llm.create_completion(chat(tok, q), max_tokens=20, temperature=0)
print("llama.cpp:", r["choices"][0]["text"].strip())
print("PyTorch:  ", ask(load("minnow-chat"), tok, q))
llm.close()
```
No. The original makes the same mistake. A conversion can only copy what the model knows. This is why you compare with the original, and not with the truth, when you test a conversion.
:::

::: quiz The GGUF file answers with broken words, the original folder is fine. Where do you look first?
- [ ] The model needs more training
- [x] The tokenizer and the chat format that went into the file
- [ ] The laptop has too little memory
---
Weights that are wrong usually give nonsense, a wrong tokenizer or template gives strange or broken answers. Too little memory gives an error or a very slow answer, not other words.
:::

::: recap
- GGUF is one file with weights, settings and tokenizer, for llama.cpp and the programs built on it.
- Converting copies the numbers under new names and learns nothing. Quantising is the second step, and it loses digits.
- Test the new file against the original with the same questions at temperature 0.
- Keep the 16-bit original. All small files are made from it.
:::
