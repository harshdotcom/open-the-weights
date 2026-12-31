---
title: Open models, small to huge
lead: "The open-weight models of this course on 31 December 2026: how many weights, how much text at once, what licence, and how much disk. Press a column head to sort by it."
---
Read on 31 December 2026 on each model's own page at Hugging Face, which the first column opens. Some pages came as a copy from November or December.

- **B** is a billion weights. **All weights** decides the memory you need. **Used per token** decides the speed. When both are the same, the model is dense: every weight works for every token. When the second is much smaller, the model has [experts](@experts).
- **Context** is the longest text, in thousands of tokens: 262K is 262 thousand, 1,000K is a million. Some models go further with an extra setting.
- **On disk** is the size that the page showed. **calc** marks our own sum, and **-** means not stated, or not opened.
- No size given? Weights in billions times 2 is the size in GB at 16 bits, and times 0.5 at an ideal 4 bits. [Why](@number-formats).
- All of these are **open-weight**. Only a few also publish their data and code, such as Olmo and, in large part, SmolLM3. [The difference](@open-or-not).

## Small: up to 9 billion

::: sortable
| Model | Maker | All weights | Used per token | Context | Licence | Reads | On disk |
|---|---|---|---|---|---|---|---|
| [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) | Hugging Face | 0.135 B | 0.135 B | 8K | Apache 2.0 | text | 0.27 GB |
| [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) | Alibaba | 0.8 B | 0.8 B | 262K | Apache 2.0 | text, image, video | 1.77 GB |
| [Llama-3.2-1B](https://huggingface.co/meta-llama/Llama-3.2-1B) | Meta | 1 B | 1 B | - | Llama 3.2 | text | - |
| [LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B) | Liquid AI | 1.73 B | 1.73 B | 256K | LFM Open 1.0 | text | - |
| [Aion-1.0-Instruct-2.3B](https://huggingface.co/microsoft/Aion-1.0-Instruct-2.3B) | Microsoft | 2.29 B | 2.29 B | 33K | MIT | text | - |
| [Param-1-2.9B-Instruct](https://huggingface.co/bharatgenai/Param-1-2.9B-Instruct) | BharatGen, India | 2.9 B | 2.9 B | 2K | Apache or MIT | text | - |
| [SmolLM3-3B](https://huggingface.co/HuggingFaceTB/SmolLM3-3B) | Hugging Face | 3 B | 3 B | 64K | Apache 2.0 | text | 6.17 GB |
| [granite-4.2-3b](https://huggingface.co/ibm-granite/granite-4.2-3b) | IBM | 3 B | 3 B | 128K | Apache 2.0 | text | - |
| [Llama-3.2-3B](https://huggingface.co/meta-llama/Llama-3.2-3B) | Meta | 3 B | 3 B | - | Llama 3.2 | text | - |
| [Phi-4-mini-instruct](https://huggingface.co/microsoft/Phi-4-mini-instruct) | Microsoft | 3.8 B | 3.8 B | 128K | MIT | text | - |
| [Ministral-3-3B-Instruct-2512](https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512) | Mistral | 3.8 B | 3.8 B | 256K | Apache 2.0 | text, image | - |
| [gemma-4-E2B-it](https://huggingface.co/google/gemma-4-E2B-it) | Google | 5.1 B | 2.3 B | 128K | Apache 2.0 | text, image, audio | - |
| [Olmo-3-7B-Instruct](https://huggingface.co/allenai/Olmo-3-7B-Instruct) | Ai2 | 7 B | 7 B | 65K | Apache 2.0 | text | - |
| [gemma-4-E4B-it](https://huggingface.co/google/gemma-4-E4B-it) | Google | 8 B | 4.5 B | 128K | Apache 2.0 | text, image, audio | - |
| [Apertus-v1.5-8B](https://huggingface.co/swiss-ai/Apertus-v1.5-8B) | Swiss AI | 8 B | 8 B | 262K | Apache 2.0 with a use policy | text, image, audio | - |
| [Falcon-H1R-7B](https://huggingface.co/tiiuae/Falcon-H1R-7B) | TII | 8 B | 8 B | 262K | Falcon LLM | text | - |
| [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) | Alibaba | 8.19 B | 8.19 B | 41K | Apache 2.0 | text | 16.4 GB calc |
| [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) | Alibaba | 9 B | 9 B | 262K | Apache 2.0 | text, image, video | 19.3 GB |
:::

- **First downloads**: SmolLM2-135M, Qwen3.5-0.8B and SmolLM3-3B are small, free to use (Apache 2.0) and need no special computer. [More on small models](@small-models).
- **Families**: Qwen3.5 also comes with 2B and 4B, Granite 4.2 with 8B, Ministral 3 with 8B and 14B.
- **Gemma E2B and E4B** keep a large table of word numbers beside the network, so the file holds more than the name says.
- **SmolLM3** reaches 128K, **Granite 4.2** 512K and **Qwen3.5-9B** 1,010K with an extra setting.
- **Liquid's licence** allows business use only for companies that earn less than 10 million dollars a year.
- **Param-1** (Hindi and English) names two licences on its own page: Apache 2.0 at the top and MIT in the text.
- **Llama 3.2**: the pages were not opened, so the size is only what the name says.
- **Apertus** asks you to accept a use policy and share your e-mail address before the download.

## Middle: 10 to 80 billion

::: sortable
| Model | Maker | All weights | Used per token | Context | Licence | Reads | On disk |
|---|---|---|---|---|---|---|---|
| [gemma-4-12B-it](https://huggingface.co/google/gemma-4-12B-it) | Google | 11.95 B | 11.95 B | 256K | Apache 2.0 | text, image, audio | 24 GB |
| [Krutrim-2-instruct](https://huggingface.co/krutrim-ai-labs/Krutrim-2-instruct) | Ola Krutrim, India | 12 B | 12 B | 128K | Krutrim Community | text | - |
| [Param2-17B-A2.4B-Thinking](https://huggingface.co/bharatgenai/Param2-17B-A2.4B-Thinking) | BharatGen, India | 17 B | 2.4 B | 33K | Apache 2.0 | text | - |
| [gpt-oss-20b](https://huggingface.co/openai/gpt-oss-20b) | OpenAI | 21 B | - | - | Apache 2.0 | text | - |
| [gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it) | Google | 25.2 B | 3.8 B | 256K | Apache 2.0 | text, image | - |
| [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) | Alibaba | 27 B | 27 B | 262K | Apache 2.0 | text, image, video | 55.6 GB |
| [Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) | Meta | 29.6 B | 29.6 B | 1,000K | Apache 2.0 | text, image, video | - |
| [NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16) | NVIDIA | 30 B | 3 B | 1,000K | OpenMDW 1.1 | text | - |
| [granite-4.2-30b](https://huggingface.co/ibm-granite/granite-4.2-30b) | IBM | 30 B | 30 B | - | Apache 2.0 | text | - |
| [gemma-4-31B-it](https://huggingface.co/google/gemma-4-31B-it) | Google | 30.7 B | 30.7 B | 256K | Apache 2.0 | text, image | - |
| [Olmo-3.1-32B-Think](https://huggingface.co/allenai/Olmo-3.1-32B-Think) | Ai2 | 32 B | 32 B | 65K | Apache 2.0 | text | - |
| [sarvam-30b](https://huggingface.co/sarvamai/sarvam-30b) | Sarvam, India | 32 B | 2.4 B | 131K | Apache 2.0 | text | 129 GB |
| [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) | Alibaba | 57 B | 3 B | 1,049K | Apache 2.0 | text, image, video | 114 GB |
| [Apertus-v1.5-70B](https://huggingface.co/swiss-ai/Apertus-v1.5-70B) | Swiss AI | 70 B | 70 B | - | - | - | - |
:::

- **Qwen4-35B-A3B**: 35 billion in the network, plus a lookup table of 20 billion and a small helper of 2 billion. The file holds all 57.
- **sarvam-30b** is stored with 32 bits for each number. In 16 bits it would need half the disk. It is made for 22 Indian languages and English.
- **Param2** is made for more than 22 Indian languages.
- **Krutrim-2** needs a separate licence for many business uses. Read the licence first.
- **gpt-oss-20b** and **Apertus 70B**: their own pages were not read in full.
- **Olmo 3.1** publishes weights, data and training code.

## Large: from 95 billion

::: sortable
| Model | Maker | All weights | Used per token | Context | Licence | Reads | On disk |
|---|---|---|---|---|---|---|---|
| [NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) | Mistral | 95.2 B | 6.7 B | 1,000K | Mistral 5 Ecosystem | text, image | - |
| [sarvam-105b](https://huggingface.co/sarvamai/sarvam-105b) | Sarvam, India | 105 B | 10.3 B | 128K | Apache 2.0 | text | 424 GB |
| [Llama-4-Scout-17B-16E-Instruct](https://huggingface.co/meta-llama/Llama-4-Scout-17B-16E-Instruct) | Meta | 109 B | 17 B | 10,000K | Llama 4 | text, image | - |
| [gpt-oss-120b](https://huggingface.co/openai/gpt-oss-120b) | OpenAI | 117 B | 5.1 B | 131K | Apache 2.0 | text | 65.3 GB |
| [Mistral-Small-4-119B-2603](https://huggingface.co/mistralai/Mistral-Small-4-119B-2603) | Mistral | 119 B | 6.5 B | 256K | Apache 2.0 | text, image | - |
| [Mistral-Medium-3.5-128B](https://huggingface.co/mistralai/Mistral-Medium-3.5-128B) | Mistral | 128 B | 128 B | 256K | changed MIT | text, image | - |
| [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) | Alibaba | 180 B | 6 B | 262K | Qwen Community | text, image, video | 360 GB calc |
| [GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash) | Z.ai | 320 B | 18 B | - | MIT | text, image | - |
| [NemoChonk-Flash-422B-A24B-Preview](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview) | Mistral | 422.1 B | 24.1 B | 1,000K | Mistral 5 Ecosystem | text, image | - |
| [MiniMax-M3.1-Flash](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash) | MiniMax | 428 B | 23 B | 1,000K | MiniMax Community | text, image, video | - |
| [NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16) | NVIDIA | 550 B | 55 B | 1,000K | OpenMDW 1.1 | text | - |
| [GLM-5.4](https://huggingface.co/zai-org/GLM-5.4) | Z.ai | 754 B | - | 1,049K | GLM-5.4 | text | 780 GB |
| [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | DeepSeek | 763 B | 16 B | 1,000K | MIT | text, image | 510 GB |
| [Muse-Spark-Open-816B-A42B](https://huggingface.co/meta-models/Muse-Spark-Open-816B-A42B) | Meta | 816 B | 42 B | 1,000K | Muse Model | text, image, video, audio | - |
| [Mistral-Large-4-1T-A52B](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B) | Mistral | 1,000 B | 52 B | 1,000K | Mistral Ecosystem | text, image | 1,060 GB |
| [DeepSeek-V4-Pro](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro) | DeepSeek | 1,600 B | 49 B | 1,000K | MIT | text | - |
| [Qwen3.8-2.4T-A95B](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B) | Alibaba | 2,400 B | 95 B | 262K | Qwen3.8-Max | text | 4,890 GB |
| [Kimi-K3.1-Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro) | Moonshot AI | 2,800 B | 104 B | 1,049K | Kimi K3.1-Pro | text, image | 1,560 GB |
:::

- The two **NemoChonk** previews are Mistral 5 Nano and Mistral 5 Flash.
- **gpt-oss-120b** is stored in about 4 bits and fits on one GPU with 80 GB. The whole folder has 196 GB, because it holds the model more than once.
- **Kimi-K3.1-Pro** has more weights than the largest Qwen and needs a third of its disk, because it is stored in 4 bits.
- **DeepSeek-V4.1-Flash** has 552 billion weights in the network and 196 billion in a lookup table; the site counts 763 in all. It uses 8 billion per token while it reads and 16 billion while it writes.
- **Qwen3.8-Flash-Next** has 125 billion in the network, the rest is a lookup table and a helper.
- **MiniMax-M3.1-Flash**: the page says 428 billion, and the data of the site says 220 billion. Business use needs a notice to the maker first.
- **Mistral-Large-4** has about 1,000 billion weights. The 52 billion include the word table; without it, 49.
- **GLM-5.4** does not say how many weights work per token.
- **Llama 4** has a second size, Maverick, with 402 billion.
- What hardware such a model needs is in [big models on one server](@big-one-server) and [on many](@big-many-servers).

## Before you download

1. Read the licence file in the exact folder that you download. [How licences differ](@licences).
2. Check that the maker, not a stranger, put it there. [How to read a model page](@read-card).
3. Work out whether it fits with [the calculator](@calculators).
4. Try it with [twenty questions of your own](@own-test). New models come every month, and this table will be old soon.
