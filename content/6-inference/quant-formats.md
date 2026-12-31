---
title: Which small file to download
lead: "Q4_K_M, GPTQ, AWQ, FP8, NVFP4, NF4: the names look like a password. After this you can choose the right file in a minute."
docs: llama.cpp quantize | https://raw.githubusercontent.com/ggml-org/llama.cpp/master/tools/quantize/README.md; vLLM quantisation | https://raw.githubusercontent.com/vllm-project/vllm/v0.36.0/docs/features/quantization/README.md; bitsandbytes in transformers | https://raw.githubusercontent.com/huggingface/transformers/main/docs/source/en/quantization/bitsandbytes.md
---
::: strip
```fig h=250 alt="The name Q4_K_M cut into three parts: Q4 about four bits, K the k-quant method, M the medium mix."
t(180, 30, 'read the name', {b:true});
[['Q4', 26, 'about 4 bits\nper weight', 'hot'], ['K', 142, 'method with\nshared scales', 'neg'], ['M', 258, 'medium mix:\nsome tables\nget more bits', 'pos']].forEach(([s, x, l, c]) => { box(x, 60, 76, 56, s, {mono:true, size:26, b:true, c}); arrow([x + 38, 120], [x + 38, 146], {c}); t(x + 38, 168, l, {size:13.5, c:'soft'}); });
t(122, 96, '_', {mono:true, size:24, c:'soft'}); t(238, 96, '_', {mono:true, size:24, c:'soft'});
```
A file name on Hugging Face tells you the bits, the method and the mix.

```fig h=250 alt="Added perplexity of Llama 3 8B: Q8_0 almost zero, Q6_K, Q5_K_M and Q4_K_M small, Q3_K_M 0.66, Q2_K 3.5."
t(180, 24, 'damage against size', {b:true});
plot(52, 46, 286, 136, [{p:[[3.18, 3.52], [4.02, .657], [4.92, .175], [5.72, .057], [6.59, .022], [8.55, .003]], c:'pos', dots:true}], {x0:3, x1:9, y0:0, y1:3.7, xt:[[3, '3'], [5, '5'], [7, '7'], [9, '9']], yt:[[0, '0'], [1, '1'], [2, '2'], [3, '3']], xl:'file in GB, a model of 8 billion weights', yl:''});
t(74, 60, 'Q2_K', {a:'start', size:13.5}); t(108, 139, 'Q3_K_M', {a:'start', size:13.5}); t(150, 168, 'Q4_K_M', {a:'start', size:13.5, c:'hot'}); t(318, 170, 'Q8_0', {size:13.5});
```
The bend is where most people stop. Left of it a little space costs much quality. (llama.cpp's own measurement.)
:::

## First question: which program will read it?

The rounding is [the same idea everywhere](@fewer-bits). What differs is how the numbers are packed, and each program reads only some packings. So don't begin with the bits. Begin with the program.

| You run it with | Look for | Notes |
| --- | --- | --- |
| llama.cpp, Ollama, LM Studio | **GGUF**: Q4_K_M, Q5_K_M, Q8_0 | one file, processor or GPU or both |
| vLLM on a new GPU | **FP8**, or **NVFP4** on Blackwell | FP8 needs the generation Ada (RTX 4090, L4), Hopper (H100) or newer. Blackwell is the one after them (RTX 5090, B200) |
| vLLM on an older GPU | **INT8**, or 4 bits as **GPTQ** or **AWQ** | on A100 and RTX 3090 there is no FP8 |
| Fine-tuning with QLoRA | the full model, rounded while loading to **NF4** | [bitsandbytes](@qlora) does it, no special file |
| A Mac with MLX-LM | MLX folders, 4 or 8 bits | names often end in `-4bit` |

The table is from the documentation of these programs and the GPU data sheets, read on 31 December 2026. vLLM can read GGUF too, and it can round a normal model to FP8 while loading.

Two of the names are easy to confuse. **FP8** and **NVFP4** are small floating-point numbers that the chip can calculate with directly. **INT4 weights** (GPTQ, AWQ, "W4A16") are only stored small, and the sums run in 16 bits.

## Four bits are not four bits

A block of numbers also needs its [scale](@fewer-bits). So a "4-bit" file is always larger than half a byte per weight. The `gguf` package knows how each type is packed.

```python run
from gguf import GGML_QUANT_SIZES, GGMLQuantizationType as T

for name in ("F16", "Q8_0", "Q5_K", "Q4_0", "Q4_K", "Q3_K", "Q2_K"):
    weights, size = GGML_QUANT_SIZES[T[name]]
    print(f"{name:5} {weights:3} weights in {size:3} bytes"
          f" = {size * 8 / weights:.2f} bits each")
```

Q4_0 takes 32 weights, half a byte each, and 2 bytes for the scale: 18 bytes, so 4.5 bits per weight. And a whole Q4_K_M **file** mixes types: it gives some important tables more bits.

::: hand How many bits has a real Q4_K_M?
llama.cpp lists 4.58 GiB for Llama 3 8B as Q4_K_M, and 7.96 GiB as Q8_0. Q8_0 has 8.5 bits for each weight. Find the bits per weight of Q4_K_M. (You don't need the number of weights.)
---
Same weights, so the sizes stand in the same relation as the bits: 4.58 / 7.96 x 8.5 = **4.9 bits**. In the calculators of this course, "typical 4-bit file" uses 4.5. For Q4_K_M plan with about 5.
:::

Here is llama.cpp's own table for that model. "Added perplexity" is the damage: how much more surprised the model is by a normal text. Its list calls the unit G, and the sums show that it means GiB (1.074 GB).

| File | Size | Added perplexity |
| --- | --- | --- |
| Q8_0 | 7.96 GiB | 0.003 |
| Q6_K | 6.14 GiB | 0.022 |
| Q5_K_M | 5.33 GiB | 0.057 |
| **Q4_K_M** | 4.58 GiB | 0.175 |
| Q3_K_M | 3.74 GiB | 0.657 |
| Q2_K | 2.96 GiB | 3.520 |

::: idea A rule that is usually right
Take the largest file that leaves room for [the cache](@cache-size). For llama.cpp, begin with Q4_K_M: it is also what `-hf` picks when you name none. Go up to Q5 or Q6 if you have memory left. Below 4 bits, prefer a smaller model in better quality, and test both.
:::

## Two commands

On your own computer, `llama` fetches the file for you. Without a choice it takes Q4_K_M. For another one, add its name after a colon, as in `NAME-GGUF:Q8_0`. On a server, let vLLM round a full model while it loads.

```sh plain gpu
$ llama cli -hf ggml-org/Qwen3.5-0.8B-GGUF
$ vllm serve meta-llama/Llama-3.1-8B --quantization fp8_per_tensor
```

A model that was published in a small format needs no flag in vLLM: it reads the format from the `config.json`. How to make a GGUF file yourself is shown in [Turn Minnow into a GGUF](@make-gguf).

::: trap Quantising what is already quantised
Someone downloads a 4-bit file and wants "8 bits for better quality". Rounding can't be undone: the lost digits do not come back, and the file only gets larger. Always start from the original weights in 16 bits.
:::

::: trap The wrong download
A GGUF repository often holds ten or more versions of the same model, side by side. Downloading the whole repository can mean 60 GB for a model of 5. Pick one file. (Other repositories hold extra copies too: `gpt-oss-120b` needs 65 GB of weights, and its whole repository has 196 GB.)
:::

::: exercise Choose for three people
Asha has a laptop with 16 GB of memory and wants a 9B model. Ravi has an A100 with 80 GB and serves a 32B model with vLLM. Tara wants to fine-tune a 7B model on one 16 GB card. Which format does each take?
---
**Asha**: GGUF, Q4_K_M. 9 billion x 4.9 / 8 = 5.5 GB, with room for the cache and her other programs. Q8_0 would be 9.6 GB, possible but tight.

**Ravi**: the A100 has no FP8. INT8 needs 32 GB, 4 bits as GPTQ or AWQ need 16 GB and leave more room for people. He tests both.

**Tara**: the original model, loaded as NF4 with bitsandbytes for QLoRA. A GGUF file is for running, not for training.
:::

::: quiz Your GPU is an RTX 3090 and you use vLLM. Which file is a poor choice for speed?
- [ ] A 4-bit AWQ model
- [ ] An INT8 model
- [x] An FP8 model
---
The RTX 3090 has no FP8 units in its data sheet. The small file may save memory, but the chip cannot calculate in that format.
:::

::: recap
- Choose the program first, then the packing it reads, then the bits.
- Scales make a 4-bit file about 4.5 to 5 bits per weight.
- Q4_K_M is a good first try for GGUF, FP8 for a server with a newer GPU.
- Always quantise from the original, and test the result.
:::
