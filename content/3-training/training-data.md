---
title: What a model reads before you meet it
lead: "The data decides what a model knows, which languages it speaks and which mistakes it repeats. You follow a real recipe from 252 billion web pages down to the text that is used."
docs: OLMo 3, with the Dolma 3 data | https://arxiv.org/html/2512.13961; FineWeb | https://arxiv.org/abs/2406.17557; SmolLM3 | https://huggingface.co/blog/smollm3
---
::: strip
```fig h=280 alt="Of 252.6 billion web documents, 38.8 billion pass simple rules, 12.8 billion are left without exact copies and 9.7 billion at the end."
const S = [[252.6, 'all pages', 'sand'], [38.8, 'simple rules', 'sand'], [12.8, 'no copies', 'sand'], [9.7, 'no near copies', 'hot']]; t(180, 24, 'billions of web documents', {b:true});
S.forEach(([v, s, c], i) => { const w = 330 * v / 252.6, y = 46 + i * 58; path(`M${180 - w / 2} ${y}H${180 + w / 2}V${y + 24}H${180 - w / 2}Z`, {fill:c}); t(180, y + 43, `${v}  ${s}`, {size:14.5}); });
```
Drawn to scale: the path of web text into Dolma 3, the open data of the OLMo 3 models. Fewer than 4 of 100 pages are left, and the final mix takes only a part of those.

```fig h=280 alt="The mix that OLMo 3 read: 76.1% web pages, 13.6% science papers, 6.9% code, 2.6% maths, 0.9% arXiv."
t(180, 24, 'what OLMo 3 read, in %', {b:true});
bars(8, 48, [['web pages', 76.1, 'sand'], ['science PDFs', 13.6, 'sand'], ['code', 6.9, 'sand'], ['maths pages', 2.6, 'sand'], ['arXiv', .9, 'sand'], ['Wikipedia', .04, 'hot']], {w:170, lw:106, rh:36, fmt:v => String(v), size:14.5});
```
5.9 trillion tokens in all, the reading of the 7B model. Wikipedia is famous, and it is a rounding error.
:::

## Where the text comes from

A base model learns by [guessing the next token](@loss), so any text can teach it. Most of it is web pages. A foundation called Common Crawl has copied public pages for years and gives the copies away. On top come code, scientific papers, books, encyclopedias and pages with maths.

How much is needed? These are the makers' own numbers, read on 31 December 2026:

```fig w=360 h=270 alt="Tokens read in training: OLMo 3 32B 5.5 trillion, SmolLM3 11.2, DeepSeek-V3 14.8, Llama 3.1 405B 15, LFM3 1.7B 22, DeepSeek-V4 more than 32 trillion."
t(180, 24, 'trillions of tokens', {b:true});
bars(6, 40, [['OLMo 3 32B', 5.5], ['SmolLM3 3B', 11.2], ['DeepSeek-V3', 14.8], ['Llama 3.1 405B', 15], ['LFM3 1.7B', 22], ['DeepSeek-V4', 32]], {w:176, lw:122, rh:37, c:'sand', size:14, fmt:v => v === 32 ? '32+' : String(v)});
```

Sources: [OLMo 3](https://arxiv.org/html/2512.13961), [SmolLM3](https://huggingface.co/blog/smollm3), [DeepSeek-V3](https://arxiv.org/abs/2412.19437), [Llama 3.1](https://huggingface.co/meta-llama/Llama-3.1-405B), [LFM3](https://huggingface.co/LiquidAI/LFM3-1.7B), [DeepSeek-V4](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro). The size of the model and the amount of text do not go together. You will see why in [Bigger model or more text?](@scaling-laws)

::: hand How long would you need?
You read 250 words a minute, 8 hours a day, every day. Take 0.75 words for one token. How many years do 11.2 trillion tokens take?
---
11.2 trillion tokens are 8.4 trillion words. You read 250 · 60 · 8 · 365 = 43.8 million words a year. That makes about 192,000 years. A model needs far more text than a person, and still it does not learn like one.
:::

## The cleaning is the real work

Raw web text is full of menus, spam, lists of keywords and the same article on a hundred sites. The tools that clean it are large, but their ideas fit in 30 lines.

```python run hl=19-27
import re
from corpus import stories

good = stories(300)
raw = (good + good[:80]                                     # exact copies
       + [s.replace("One", "one").replace(".", " .") for s in good[:60]]
       + ["Home | Shop | Login | Home | Shop | Login"] * 25
       + ["BUY NOW!!! $$$ best price $$$ BUY NOW!!!"] * 25)

def looks_like_text(s):
    letters = sum(c.isalpha() or c == " " for c in s) / len(s)
    words = s.split()
    return letters > 0.9 and len(set(words)) / len(words) > 0.4 and "." in s

def plain(s):
    return re.sub(r"[^a-z]+", " ", s.lower()).strip()

print("raw            ", len(raw))
step = [s for s in raw if looks_like_text(s)]
print("simple rules   ", len(step))
step = list(dict.fromkeys(step))
print("no exact copies", len(step))
first = {}
for s in step:
    first.setdefault(plain(s), s)       # keep the first of each kind
step = list(first.values())
print("no near copies ", len(step))
```

The 300 good stories are back, and everything else is gone. Real pipelines have the same order with stronger tools. They find near copies with hashes of small word groups, and use a small model that scores each page: "would this page help a student?"

Copies are worse than they look. A text that appears 500 times is easily [learned by heart](@overfitting) instead of understood, and that includes private data that somebody once put online.

## The mix changes during the run

Many models do not get the same mix from start to end. SmolLM3 began with 85% web, 12% code and 3% maths. In the last stage it read 63% web, 24% code and 13% maths. The share of code and maths, the harder text, grows late, when the model can use it.

The mix also decides what a model is bad at. If one token in a thousand is Hindi, the model will be much weaker in Hindi than in English. This is one reason why models made in India, such as [Param-1](https://huggingface.co/bharatgenai/Param-1-2.9B-Instruct) or [Sarvam](https://huggingface.co/sarvamai/sarvam-30b), choose their own mix.

::: note Whose text is it?
Most of this text was written by people who were never asked. Whether training on it is allowed is still argued in courts, and the answer differs between countries. In the EU, makers of general models must [respect a rights holder's "no"](https://artificialintelligenceact.eu/article/53/) and publish a summary of what they trained on, open models included. Few makers show the data itself. For your own project the safe rule is short: use text that you wrote, that has a licence which allows it, or that you have permission for. This is not legal advice.
:::

::: trap "The model has read everything, so it knows my topic"
A model knows a fact well when many different pages repeat it. A fact that stood on two pages is weak, and one that was published after the data was collected is missing. Look for the **knowledge cut-off** on the model card. For fresh or rare facts, [give the text to the model](@need-tuning) in the prompt.
:::

::: exercise Too strict
Change `looks_like_text` so that it keeps only texts with more than 28 words. What do you lose? What would the same mistake do to a real model?
---
```python run
from corpus import stories

good = stories(300)
long = [s for s in good if len(s.split()) > 28]
print(len(long), "of", len(good), "stories are left")
talk = lambda ss: sum("talked for a long time" in s for s in ss)
print("stories where two people talk:", talk(good), "->", talk(long))
```
Nearly all stories in which two people talk are short, so a rule about length removed a topic. Real filters do this too: a rule for "good English" can remove dialects, poems and jokes. Always look at what a filter throws away.
:::

::: quiz The web part of Dolma 3 shrank from 252.6 to 9.7 billion documents. Which step removed the most?
- [x] Simple rules about length, symbols, repetition and language
- [ ] Removing exact copies
- [ ] Removing near copies
---
The rules cut it to 38.8 billion, a loss of 84.6%. After that, removing exact copies took two thirds of what was left.
:::

::: recap
- Pretraining text is mostly web pages, plus code, papers and maths.
- Most raw text is thrown away: rules first, then copies, then near copies.
- The mix decides what the model is good at, and often gets harder towards the end.
- Whether a text is on the web and whether you may train on it are two questions.
:::
