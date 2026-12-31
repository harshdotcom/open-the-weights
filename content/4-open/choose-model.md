---
title: How to find the right model
lead: "One method for small and large: from a sentence about your job to one model, in six steps. Then two decisions worked out with real numbers."
docs: Search on Hugging Face | https://huggingface.co/models; Sarvam-30B | https://huggingface.co/sarvamai/sarvam-30b; DeepSeek-V4.1-Flash | https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214
---
::: strip
```fig h=290 alt="A funnel in five stages: all open models, licence, memory, boards, own test, and one model is left."
[['all open models', 328, 'n'], ['licence allows it', 268, 'card'], ['fits in memory', 208, 'card'], ['good on two boards', 176, 'card'], ['passes my test', 138, 'neg']].forEach(([s, w, f], i) => box(180 - w / 2, 12 + i * 46, w, 36, s, {fill:f, dash: !i, size:15, b: i === 4}));
arrow([180, 236], [180, 254]); t(180, 278, 'the smallest one that is left', {b:true, c:'hot'});
```
The cheap checks come first. Testing takes your time, so only a few models get that far.

```fig h=290 alt="A staircase of model sizes, 2B, 4B, 9B, 30B, 120B. You climb until the test is passed, and stop there."
[['2B', '9'], ['4B', '14'], ['9B', '18'], ['30B', ''], ['120B', '']].forEach(([s, n], i) => { const x = 14 + i * 67, h = 48 + i * 36; box(x, 246 - h, 62, h, '', {fill: i === 2 ? 'hot' : i < 2 ? 'soft' : 'card', r:3}); t(x + 31, 268, s, {b:true}); if (n) t(x + 31, 246 - h + 24, n + '/20', {size:14, c:'on'}); });
t(20, 40, 'target: 18 of 20', {a:'start', b:true}); t(20, 62, 'an example', {a:'start', size:13, c:'soft'}); arrow([165, 92], [165, 120], {c:'hot'}); t(150, 86, 'stop here', {size:14, c:'hot'});
```
Climb from the small side. The first size that reaches your target is your model.
:::

## The six steps

1. **Say the job in one sentence**, with the language, the kind of text and the worst mistake. "Answer delivery questions in Hindi and English from our help page. Never invent a date."
2. **Write [20 test questions](@own-test)** and a target, for example 18 of 20.
3. **Check the [licence](@licences).** Business or not? Do you sell the model itself?
4. **Check the memory.** Which machine do you have, or can you pay for? That gives the largest size.
5. **Make a short list of three** from the search page and [two boards](@leaderboards).
6. **Test from small to large**, and stop at the first that reaches the target.

If none reaches it: improve the prompt, add the right text to it, then [fine-tune](@need-tuning), and only then buy a larger size.

## Find a small model

Open [huggingface.co/models](https://huggingface.co/models). These filters stood on the page when we read it (a copy of 28 December 2026):

- **Tasks**: Text Generation, or the kind that also reads pictures.
- **Parameters**: move the slider so that it ends at 12B, or at 6B for a laptop with 8 GB.
- **Licenses**: apache-2.0 or mit.
- **Languages**: yours.
- **Apps** or **Libraries**: llama.cpp, Ollama or GGUF for a laptop, vLLM for a server.
- **Base only**: switch it on only if you will train the model yourself.

Then open the page of the **maker**, not of the first copy in the list, and [read it](@read-card). Start with the names in [Small models](@small-models).

## Find a large model

The page is the same. Let the slider begin at 32B, because its next mark, 128B, would hide gpt-oss-120b and Sarvam-105B. And the order of the questions changes. For a small model you ask first "is it good enough?". For a large one you ask first "can I run it at all?":

- Look at the **total size of the files**, not at the active weights. Divide it by the memory of one GPU.
- Look for the filter **Inference Available**: someone already runs it, so you can test it today for a few cents.
- Read the licence slowly. Conditions are most common here.
- See what machine the maker names, and take that as the minimum.

Names to begin with, from small to huge, are in [Large models](@large-models).

## Let a program do the boring part

The numbers are those of the makers' pages, read on 31 December 2026: billions of weights in the files, size of the files, licence.

```python run
models = [("Qwen3.5-9B", 10, 19.3, "Apache"), ("gemma-4-12B-it", 12, 24, "Apache"),
          ("Qwen3.8-27B", 28, 55.6, "Apache"), ("sarvam-30b", 32, 129, "Apache"),
          ("gpt-oss-120b", 117, 65.3, "Apache"),
          ("DeepSeek-V4.1-Flash", 763, 510, "MIT"),
          ("GLM-5.4", 754, 780, "GLM"), ("Kimi-K3.1-Pro", 2800, 1560, "Kimi")]

def shortlist(title, memory, licences):
    room = memory * 0.85                       # leave some for the cache
    print(f"{title}: {memory} GB, room for {room:.0f} GB of weights")
    for name, billions, files, licence in models:
        if licence not in licences:
            continue
        if files <= room:
            print(f"  {name:20} as published, {files} GB")
        elif billions <= room:
            print(f"  {name:20} in 8 bits, {billions} GB")
        elif billions / 2 <= room:
            print(f"  {name:20} in 4 bits, {billions / 2:.0f} GB")

shortlist("one card", 24, {"Apache", "MIT"})
shortlist("8 x H200", 8 * 141, {"Apache", "MIT", "GLM", "Kimi"})
```

## Decision 1: a help bot, one GPU

**Job.** Answer delivery questions in Hindi and English from a help page. A shop, 24 GB card, about ten customers at a time.

- *Licence*: the shop earns money, so Apache or MIT.
- *Memory*: four models fit, and three are enough for a test. The 9B as published leaves hardly 5 GB for the cache of ten people, so use its 8-bit form too.
- *Short list*: Qwen3.5-9B (8 bits, about 10 GB), Sarvam-30B (4 bits, about 16 GB) because of Hindi, Qwen3.8-27B (4 bits, about 14 GB).
- *Order*: 9B first. The facts are in the help page, so a small model has a fair chance.
- *Speed*: Sarvam-30B uses only 2.4B weights for each token. If quality is equal, it can answer faster than the dense 27B, although its file is larger. Why, you see in [The speed limit](@speed-limit).

**Choice before the test:** Qwen3.5-9B. **What would change it:** fewer than 18 of 20, or bad Hindi. Then Sarvam-30B.

## Decision 2: a code helper for a company

**Job.** Change code in many files, for 300 developers. The code must stay in the house. Money for one server with 8 H200.

- *Licence*: used inside the company, not sold. Apache and MIT are free of questions, and by our reading GLM-5.4 allows it as well.
- *Memory*: 1,128 GB. Kimi K3.1 needs two servers, so it is out.
- *Short list*: gpt-oss-120b (65 GB), DeepSeek-V4.1-Flash (510 GB), GLM-5.4 (780 GB). Add **Qwen3.8-27B** as the small rival.
- *Order*: test all four through an API with invented code. Then look at the gap between small and large.
- *Many people*: 780 GB of weights leave about 350 GB for the caches, 510 GB leave about 620. For 300 developers this can decide more than two points on a board.

**Choice before the test:** DeepSeek-V4.1-Flash, for the free licence and the room. **What would change it:** if gpt-oss-120b or the 27B reaches the target, a machine with fewer GPUs may be enough, at a much lower price. How many you need for 300 people, a [load test](@load-test) shows.

::: idea Smallest that passes
Quality above your target is worth nothing. Memory, speed and cost are paid every day.
:::

::: trap Choosing the model first
"We use the newest model with a million tokens of context" is an answer without a question. The job comes first, then the test, then the model. If you do it the other way round, you will find reasons why your job needs the model that you already bought.
:::

::: exercise Your own decision
Kabir wants to read the total and the date from 5,000 photographed bills on a laptop with 16 GB. Walk through the six steps and name a first model.
---
Job: read two fields from a picture, worst mistake a wrong total. Test: 20 bills with the right values written down. Licence: free ones are easy to find. Memory: 16 x 0.85 = 13.6 GB, less on a laptop that also runs other programs, so up to about 9B in 8 bits. The model must read pictures: Qwen3.5 does, from 0.8B to 9B, and Gemma 4 E2B and E4B do as well. First try: Qwen3.5-4B in 8 bits, then 9B. No large model is needed before these two fail.
:::

::: quiz Two models pass your test with 18 and 19 of 20. One has 9B weights, the other 120B. Which one?
- [x] The 9B: it reaches the target and costs far less to run
- [ ] The 120B: 19 is more than 18
- [ ] Neither, because no model has 20
---
One question of difference proves nothing. If you must have 20 of 20, no model alone can promise it, and you need a check behind the model.
:::

::: recap
- Job, test, licence, memory, short list, test from small to large.
- Small: use the filters for size, licence, language and app, then go to the maker's page.
- Large: begin with the size of the files and the licence, and test through an API.
- Take the smallest that reaches your target, and write down what would change your mind.
:::
