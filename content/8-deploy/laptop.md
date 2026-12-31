---
title: A real model on your laptop
lead: "Work out which model fits your machine and how fast it can write, choose one of four programs, and have a private assistant that works without a network."
docs: llama.cpp, README | https://raw.githubusercontent.com/ggml-org/llama.cpp/master/README.md; Ollama, context length | https://raw.githubusercontent.com/ollama/ollama/main/docs/context-length.mdx; MLX LM, README | https://raw.githubusercontent.com/ml-explore/mlx-lm/main/README.md
---
::: strip
```fig h=250 alt="Three laptops with 8, 16 and 32 GB of memory, to scale, and the model that fits in each."
const u = 318 / 32; t(180, 24, 'what fits in 8, 16 and 32 GB', {b:true});
[[8, 1.23, .6, ''], [16, 5.01, 1.21, '8B'], [32, 16.5, 3, '27B']].forEach(([g, w, k, n], i) => { const y = 42 + i * 66;
  stack(20, y, g * u, 34, [['', 6, 'soft'], [n, w, 'neg'], ['', k, 'pos']], {total:g}); if (i < 2) t(28 + g * u, y + 22, g + ' GB', {a:'start', c:'soft', size:14}); });
t(312, 197, '32 GB', {size:14, c:'soft'}); t(50, 92, 'system', {size:13, c:'soft'}); t(90, 92, '2B', {size:13, c:'neg'});
t(190, 224, 'weights', {size:13.5, c:'neg'}); t(256, 224, 'cache', {size:13.5, c:'pos'}); t(50, 224, 'system', {size:13.5, c:'soft'});
```
Memory decides. The system and the browser take their part first, then the weights in 4 bits, then the cache for the conversation.

```fig h=250 alt="Most tokens per second for an 8B model in 4 bits: about 31 on an M5, 34 on an M6, 51 on a Ryzen AI Max, 123 on an M5 Max."
t(180, 24, 'an 8B model, 4 bits', {b:true});
bars(14, 44, [['M5', 31, 'neg'], ['M6', 34, 'neg'], ['Ryzen AI Max+', 51, 'neg'], ['M5 Max', 123, 'pos']], {lw:116, w:150, rh:40, fmt:v => v + ''});
t(180, 226, 'most tokens a second,\nfrom the speed of the memory', {size:13.5, c:'soft'});
```
Speed comes from the memory too: its bandwidth divided by the size of the model. Real speed is lower.
:::

## Two sums before the download

**Does it fit?** The usual file for a laptop is called `Q4_K_M`: most weights in 4 bits, some in more. On average it uses 4.9 bits for a weight, as [llama.cpp's own table](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/tools/quantize/README.md) shows. Add the [KV cache](@cache-size), and leave about 6 GB for the system and your browser (a rule of thumb).

**How fast?** To write one token, a dense model reads all its weights once. So the ceiling is the [bandwidth divided by the size](@speed-limit).

```python run type
ram, bandwidth = 16, 153            # GB, GB/s: a MacBook Pro with M5

models = {"SmolLM3-3B": 3.0, "Qwen3-8B": 8.19, "Qwen3.8-27B": 27.0}
for name, billions in models.items():
    weights = billions * 4.9 / 8    # GB
    free = ram - 6 - weights
    speed = bandwidth / weights
    word = "fits" if free > 1 else "too large"
    print(f"{name:12} {weights:5.1f} GB  {word:9}  "
          f"at most {speed:3.0f} tokens/s")
```

People read about 4 or 5 words a second, so 10 tokens a second already feels fluent. A 3B model answers faster than you can read on almost any recent machine, and it knows less. Try the largest model that fits **and** is fast enough, then one size smaller, with [your own questions](@own-test).

## Four programs

They do the same job, and LM Studio even uses llama.cpp inside. Their pages were read on 31 December 2026:

| Program | Choose it when | What it reads |
|---|---|---|
| **LM Studio** | you want a window and a download button, no commands | GGUF, and MLX on a Mac |
| **Ollama** | you want one command, and other programs should use the model | its own library of models, and GGUF |
| **llama.cpp** | you want every switch, any hardware, the smallest server | GGUF |
| **MLX-LM** | you have an Apple chip and write Python; it can also fine-tune | MLX folders |

With Ollama, two commands bring you from nothing to a chat:

```sh plain gpu
$ curl -fsSL https://ollama.com/install.sh | sh
$ ollama run gemma4
```

llama.cpp has become one program called `llama`. `cli` talks in the terminal, `serve` opens an address of the same form as [the server you wrote](@model-server):

```sh plain gpu
$ curl -LsSf https://llama.app/install.sh | sh
$ llama cli -hf ggml-org/Qwen3.5-0.8B-GGUF
$ llama serve -hf ggml-org/Qwen3.5-0.8B-GGUF
```

Its server now listens on port 9931. Older guides say 8080. On a Mac with Python:

```sh plain gpu
$ pip install mlx-lm
$ mlx_lm.chat
```

::: note
A line that ends in `| sh` runs a script from the network on your machine. Take it only from the official page of the project, and read the script first if you can. Both projects also offer normal downloads.
:::

Your apps then talk to the laptop as to any API. For Ollama:

```python plain gpu
from openai import OpenAI

client = OpenAI(base_url="http://localhost:11434/v1/", api_key="ollama")
r = client.chat.completions.create(
    model="gemma4",
    messages=[{"role": "user", "content": "Explain a KV cache in 2 sentences"}])
print(r.choices[0].message.content)
```

## When a part does not fit on the graphics card

A gaming laptop has two memories: the fast one of the graphics card and the slow one of the computer. llama.cpp can put some layers in each (`-ngl 20` means 20 layers on the card; without it, the program chooses).

::: predict A file of 10 GB. 8 GB lie on a card that reads 900 GB/s, the last 2 GB in normal memory at 80 GB/s. How much speed is lost?
```python run
card, normal = 900, 80               # GB per second, an example

all_fast = 10 / card
split = 8 / card + 2 / normal
print(f"all on the card: at most {1 / all_fast:.0f} tokens/s")
print(f"8 GB + 2 GB:     at most {1 / split:.0f} tokens/s")
print(f"the slow 2 GB take {2 / normal / split:.0%} of the time")
```
---
Two thirds of the speed is gone, for one fifth of the model. If only a little is missing, take a smaller file (`Q4_K_S`, or a smaller model) or a shorter context instead of a split. A [mixture of experts](@experts) is the exception: it reads only a few experts for each token, so it suffers less.
:::

::: trap The model "forgets" the start of your document
Often it never saw it. To save memory, some programs start with a small window. Ollama's page says 4,000 tokens on a graphics card below 24 GiB, although the model itself could read far more. Set it with `OLLAMA_CONTEXT_LENGTH=16000 ollama serve`, and check the column CONTEXT of `ollama ps`. A longer window needs a larger cache, so do the first sum again.
:::

::: exercise Your own machine
Find two numbers of your computer: the memory and its bandwidth (for a Mac, see [the table](@gpu-table)). Which is the largest model in `Q4_K_M` that leaves room for the system and still writes 10 tokens a second?
---
Two limits, and the smaller one wins:

```python run
def largest(ram, bandwidth, want=10, system=6, cache=1.5):
    by_memory = ram - system - cache
    by_speed = bandwidth / want
    size = min(by_memory, by_speed)
    why = "memory" if by_memory < by_speed else "speed"
    return f"{size:5.1f} GB, about {size * 8 / 4.9:3.0f}B, limit: {why}"

print("M6, 32 GB:        ", largest(32, 170))
print("Ryzen AI Max, 128:", largest(128, 256))
print("M5 Max, 128 GB:   ", largest(128, 614))
```
Much memory with a low bandwidth can hold a large model but writes slowly. Those machines are best with mixtures of experts.
:::

::: quiz Why does an 8B model in 4 bits need about 5 GB, and not 4?
- [ ] The file also holds the program that runs the model
- [x] `Q4_K_M` also stores scales and keeps some tables in more bits, so the average is 4.9 bits for a weight
- [ ] A gigabyte is smaller on a laptop
---
8.19 billion weights x 4.9 bits / 8 = 5.0 GB. Each small block of weights needs its scale, and some parts of the model suffer more from rounding, so they get more bits. The [table of formats](@quant-formats) shows the others.
:::

::: recap
- First two sums: weights in GB = billions x 4.9 / 8, and tokens a second at most = bandwidth / that size.
- LM Studio for a window, Ollama for one command, llama.cpp for control, MLX-LM for a Mac with Python.
- All of them can be a server of the common form, only for you, without a network.
- A small part in slow memory costs most of the speed. Check the length of the context too.
:::
