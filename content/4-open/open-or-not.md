---
title: Open-weight is not open source
lead: "You can download thousands of models. With most you get the finished numbers and nothing about how they were made. You learn to tell the two apart in one minute."
docs: The Open Source AI Definition 1.0 | https://opensource.org/ai/open-source-ai-definition; OSI's questions and answers | https://opensource.org/ai/faq; Model Openness Framework | https://arxiv.org/abs/2403.13784
---
::: strip
```fig h=270 alt="A table of three kinds of model. Closed gives nothing to download, open-weight gives the weights only, open source gives weights, code and data information."
const X = [170, 242, 316], Y = [98, 156, 214];
t(X[0], 34, 'closed', {b:true}); t(X[1], 34, 'open-\nweight', {b:true, c:'hot', size:15}); t(X[2], 34, 'open\nsource', {b:true, c:'neg'});
['the weights', 'the training\ncode', 'what the\ndata was'].forEach((s, i) => { line(12, Y[i] - 30, 348, Y[i] - 30); t(12, Y[i] + (i ? -3 : 5), s, {a:'start'}); });
[[0, 1, 1], [0, 0, 1], [0, 0, 1]].forEach((r, i) => r.forEach((v, j) => v ? tick(X[j], Y[i], 10) : line(X[j] - 7, Y[i], X[j] + 7, Y[i], {c:'soft', sw:2})));
t(180, 260, 'ask three questions, not one', {size:14, c:'soft'});
```
Three things can be handed over. Most models that people call "open source" hand over only the first.

```fig h=270 alt="A tower of layers: the weights are on top and visible, the code and the data below are hidden for an open-weight model."
minnow(180, 40, 1.1);
box(60, 76, 240, 46, 'weights', {fill:'neg', b:true}); box(60, 132, 240, 46, 'training code', {dash:true, c:'soft', tc:'soft'}); box(60, 188, 240, 46, 'data', {dash:true, c:'soft', tc:'soft'});
t(180, 260, 'an open-weight model: use it, change it, but not remake it', {size:13, c:'soft'});
```
With the weights you can run the model and train it further. You cannot see why it says what it says.
:::

## The answer in two sentences

An **open-weight** model is one whose finished numbers you can download and run on your own machine. An **open source** model also gives you what you need to understand it and build it again: the training code, and clear information about the training data.

Qwen, DeepSeek, Kimi, GLM, Mistral, Gemma, Llama, Muse, gpt-oss and Sarvam are open-weight. That is our reading of their model pages on 31 December 2026: the pages we read did not offer the full training code and data. OLMo, Pythia and SmolLM3 go much further.

The word matters because weights are not like normal source code. If you have the source code of a program, you can read how it works. If you have the weights of a model, you have a file of numbers, as you saw in [Open the file](@weights-file). It runs, but it explains nothing.

## What the definition asks for

The Open Source Initiative (OSI) has looked after the meaning of "open source" for software for many years. Its [definition for AI](https://opensource.org/ai/open-source-ai-definition) starts from four freedoms: **use** the system for any purpose, **study** how it works, **modify** it, and **share** it. To make those real, three parts must be published:

| Part | What must be there | Why you would want it |
|---|---|---|
| Weights | the trained numbers, under open terms | run it, fine-tune it |
| Code | everything used to prepare data, train and run | find out what was done, repeat it |
| Data information | where the data came from, how it was chosen and filtered | know what it has read, and what it has not |

The definition does **not** ask for every raw text. Some data cannot be shared, such as personal records. Then it must be described well enough for others to build something similar ([OSI's answers](https://opensource.org/ai/faq)).

In its test phase OSI found that Pythia, OLMo, Amber, CrystalCoder and T5 pass. Llama 2, Grok, Phi-2 and Mixtral do not. OSI says that this list is not a certificate, and it is old: newer models are not on it.

::: idea A licence is not enough
An Apache or MIT licence on the weights says what you **may do** with them. It does not make the model open source, as long as the code and the data information are missing.
:::

## See the difference with your own hands

With Minnow you have all three parts: the weights, the training code and the data, because `corpus.py` writes every text it has read. So you can ask a question that nobody can ask of an open-weight model: why does it say that?

```python run
import re
from collections import Counter
from corpus import stories
from minnow import load, tokenizer, say

print(say(load(), tokenizer(), "Zoya is a", 6))

read = stories(40000)              # every story Minnow was trained on
found = Counter(w for s in read for w in re.findall(r"Zoya is a (\w+)", s))
print("in the training data:", dict(found))
```

It read "Zoya is a doctor" 211 times and never anything else. With only the weights you see the answer. With the data you see the reason. For a real model that means: you can check whether the exam questions were in the training data, whether your language was, or whether one group of people is described badly.

## Between the two ends

Openness is not a switch. The [Model Openness Framework](https://arxiv.org/html/2403.13784v4) of the Linux Foundation has three steps, and each adds to the one before.

| Class | Adds | Examples from its [list](https://mot.isitopen.ai/) |
|---|---|---|
| III, Open Model | weights, architecture, technical report, results, model card, data card | Granite 4.1, GPT-NeoX-20B |
| II, Open Tooling | code for training, running and testing, test data | Polyglot-Ko |
| I, Open Science | the data itself, checkpoints, research paper | OLMo-7B, Pythia-12B, Amber |

On the same list gpt-oss, DeepSeek-R1, Mistral 7B and Qwen3-14B-Base are "unclassified". The page calls itself a beta that may be wrong, so use it as a hint. We read it on 31 December 2026.

If you want to learn from a model that hides little, these are good:

- [OLMo 3](https://huggingface.co/allenai/Olmo-3.1-32B-Think) (7B and 32B): weights, the data sets, the code and checkpoints from the middle of training.
- [Pythia](https://huggingface.co/EleutherAI/pythia-12b) (70M to 12B): 154 saved moments of each training run.
- [SmolLM3](https://huggingface.co/HuggingFaceTB/SmolLM3-3B) (3B): weights, data mixture and training settings. Its page says that some later data sets will still follow.

::: trap "It is on Hugging Face, so it is open source"
A download button proves one thing: you can get the file. Some of those files forbid any commercial use. Say "open-weight" until you have seen the code and the data information, and read the [licence](@licences) before you build on it.
:::

::: exercise Judge three models
Which word fits: closed, open-weight or open source? (a) You can use it through a website and an API only. (b) Weights under the MIT licence, a paper that says "trained on 32 trillion tokens", no data list and no training code. (c) Weights, data sets, training code and checkpoints, all under Apache 2.0.
---
(a) Closed. (b) Open-weight, although MIT is one of the freest licences there is. The number of tokens is not information about the data. (c) Open source.
:::

::: quiz You need to know whether your exam questions were in the training data of a model. What do you need?
- [ ] The weights, because the text is stored in them
- [ ] A free licence such as Apache 2.0
- [x] The training data, or a detailed description of it
---
The weights are made from the text, but you cannot read the text back out of them in a reliable way. A licence only gives permissions.
:::

::: recap
- Open-weight: you get the numbers. You can run and fine-tune the model.
- Open source: you also get the code and enough information about the data to study and remake it.
- Nearly all famous "open" models are open-weight. OLMo and Pythia are open source.
- For fine-tuning and serving, the weights are enough. For trust and research, they are not.
:::
