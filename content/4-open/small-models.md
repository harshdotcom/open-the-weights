---
title: Small models, and which one to try
lead: "A model of up to 9B runs on your own laptop, has no price per question, and is good at narrow work. Here is what it can do, what it cannot, and where to begin."
docs: Phi-4-mini | https://huggingface.co/microsoft/Phi-4-mini-instruct; Qwen3.5-9B | https://huggingface.co/Qwen/Qwen3.5-9B; SmolLM3-3B | https://huggingface.co/HuggingFaceTB/SmolLM3-3B
---
::: strip
```fig h=280 alt="Memory for small models in 16 bits and in 4 bits. In 4 bits even 9B needs about 4.5 gigabytes."
t(180, 24, 'memory for the weights, GB', {b:true});
const X = v => 74 + v * 13; line(X(8), 40, X(8), 236, {dash:true}); line(X(16), 40, X(16), 236, {dash:true}); t(X(8), 254, 'laptop\nwith 8', {size:13, c:'soft'}); t(X(16), 254, 'laptop\nwith 16', {size:13, c:'soft'});
[['0.8B', .8], ['3B', 3], ['4B', 4], ['9B', 9]].forEach(([n, b], i) => { const y = 46 + i * 48; t(64, y + 24, n, {a:'end', b:true}); box(74, y, b * 2 * 13, 16, '', {fill:'neg', r:2}); box(74, y + 20, b * .5 * 13, 16, '', {fill:'hot', r:2}); t(X(b * 2) + 6, y + 13, (b * 2).toFixed(1).replace('.0', '') + (i ? '' : ' in 16 bits'), {a:'start', size:13, c:'neg'}); t(X(b * .5) + 6, y + 33, (b * .5).toFixed(1).replace('.0', '') + (i ? '' : ' in 4 bits'), {a:'start', size:13, c:'hot'}); });
```
The computer needs memory for itself too, so a bar that reaches the line is already too long.

```fig h=280 alt="Two ways to ask a small model. From memory it often fails, with the page beside it, it does well."
minnow(82, 70, 1.25); minnow(82, 196, 1.25); line(16, 134, 344, 134);
t(140, 44, 'from its own memory', {a:'start', b:true}); t(140, 66, '"When was this fort built?"', {a:'start', size:14, c:'sand'}); t(140, 92, 'often wrong', {a:'start', c:'pos', b:true});
t(140, 170, 'with the text in front of it', {a:'start', b:true}); t(140, 192, 'page + "When was it built?"', {a:'start', size:14, c:'sand'}); t(140, 218, 'much better', {a:'start', c:'neg', b:true});
t(180, 268, 'few weights hold few facts', {size:14, c:'soft'});
```
Give a small model the facts. Do not ask it to remember them.
:::

## What "small" costs you

A small model has fewer numbers in which to keep what it has read. Microsoft says it plainly about its own 3.8B model: it "[does not have the capacity to store too much factual knowledge](https://huggingface.co/microsoft/Phi-4-mini-instruct)", so users may get wrong facts. The same page warns that other languages work worse than English, and names what the model is for: little memory, little computing power, quick answers.

As a rule of thumb, sort your task before you choose:

| A good job for up to 9B | A bad job for up to 9B |
|---|---|
| Sort messages into five groups | Answer any question about history, from memory |
| Pull name, date and price out of a letter | Plan and finish a long task with many tools |
| Rewrite or shorten a text you give it | Hard mathematics or large code changes |
| Answer from a page that you add to the prompt | Give advice where a wrong fact hurts someone |
| One narrow task after [fine-tuning](@need-tuning) | Many different tasks, all at top quality |

The line moves every year, and makers of small models publish surprising scores. Qwen's page claims that its 9B model answers 81.7% of a hard science test, a little more than gpt-oss-120b (80.1%) in the same table. That is the maker's own measurement. Your [own test](@own-test) decides.

## Which one to try first

All of these were read on their own pages on 31 December 2026.

| You want | Try | Weights file | Licence |
|---|---|---|---|
| To check that your code works | [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) | 269 MB | Apache 2.0 |
| A first chat on any laptop | [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) | 1.77 GB | Apache 2.0 |
| To know how it was trained | [SmolLM3-3B](https://huggingface.co/HuggingFaceTB/SmolLM3-3B) | 6.17 GB | Apache 2.0 |
| The largest of this group, for real work | [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) | 19.3 GB | Apache 2.0 |
| Pictures and sound on a small device | [Gemma 4 E2B or E4B](https://huggingface.co/google/gemma-4-E2B-it) | not read | Apache 2.0 |
| To fine-tune from a base model | Qwen3.5-0.8B-Base to 9B-Base | about the same as the chat ones | Apache 2.0 |

If you do not want to compare: take **Qwen3.5-0.8B** to learn the steps, then **Qwen3.5-9B in 4 bits** for the first real use. If the 9B passes your test, go back down to 4B and 2B and stop at the smallest one that still passes.

## Will it fit?

Weights times bytes, plus room for the cache and the program. A fifth of the memory left free is a sensible start, not a law.

```python run
models = {"Qwen3.5-0.8B": 0.8, "SmolLM3-3B": 3.0, "Qwen3.5-4B": 4.0,
          "Gemma 4 E4B": 8.0, "Qwen3.5-9B": 9.7}      # billions in the file
machines = {"8 GB": 8, "16 GB": 16, "24 GB": 24}

for name, billions in models.items():
    fits = []
    for label, memory in machines.items():
        for bits in (16, 8, 4):                       # the best that fits
            if billions * bits / 8 <= memory * 0.8:
                fits.append(f"{label}: {bits} bits")
                break
    print(f"{name:13}", " | ".join(fits))
```

Gemma 4 E4B is a good example of a name that hides something: 4.5B weights do the work, but with its embedding tables the file holds 8B. Qwen3.5-9B holds nearly 10B, because the part that reads pictures is counted too, and so its 19.3 GB in 16 bits are a little too much for our rule at 24 GB. Real 4-bit files are also a little larger than this sum, because some parts keep more bits. On a laptop without a graphics card the operating system takes its share of the same memory. More in [Will it fit?](@will-it-fit).

## Hindi and other Indian languages

Most small models learned mainly from English. For Indian languages the picture on our reading date is thin at this size:

- [Param-1 2.9B](https://huggingface.co/bharatgenai/Param-1-2.9B-Instruct) from BharatGen is made for Hindi and English. It can only read 2,048 tokens at a time. Its page names two licences, Apache 2.0 at the top and MIT in the text. Both are free ones.
- Qwen's page says that Qwen3.5 covers 201 languages and dialects. It does not promise the same quality in all of them.
- The strongest choice made in India starts one size higher: [Sarvam-30B](https://huggingface.co/sarvamai/sarvam-30b), for 22 Indian languages and English, Apache 2.0. It is a mixture of experts, 32B weights, so about 16 GB in 4 bits.

Write ten questions in your own language, the way people really type them, before you believe any of these.

::: trap Testing a small model with a quiz about facts
People ask a 1B model who won a match in 1998, laugh at the answer, and delete it. That tests memory, the weakest side of a small model. Test it on the job: give it the text, and ask for the thing you need from that text.
:::

::: exercise Pick for Tara
Tara has a laptop with 16 GB of memory and no graphics card. She wants to sort 3,000 Hindi and English customer messages into six groups, at home, because the messages are private. What does she try, and in which order?
---
Sorting into groups is a good job for a small model, and the messages never leave the laptop. She labels about 100 messages by hand. First Qwen3.5-4B in 4 or 8 bits (2 to 4 GB), because it leaves plenty of memory free. If it fails on Hindi, Qwen3.5-9B in 8 or 4 bits (9 or 4.5 GB). If that is close but not good enough, she uses her labelled messages to [fine-tune](@tune-small) the small one. Nothing here needs a model above 9B yet.
:::

::: quiz A 3B model gives wrong opening hours for your shop. What is the best first repair?
- [ ] Use a model with 100B weights
- [x] Put the opening hours into the prompt
- [ ] Ask the question three times
---
No model of any size has read your opening hours. A small model can read them from the prompt and answer well.
:::

::: recap
- Up to 9B: laptop size, private, cheap. Good at narrow tasks on text that you supply.
- Few weights hold few facts, so give it the facts.
- Start with Qwen3.5-0.8B to learn and Qwen3.5-9B for work, then go down in size while your test still passes.
- For Indian languages, test with real sentences. Sarvam-30B is the next step up.
:::
