---
title: A cache made of pages
lead: "Nobody knows how long an answer will be. Cut the memory into small pages, hand them out one at a time, and share the pages that are the same for everyone."
docs: PagedAttention and vLLM | https://arxiv.org/abs/2309.06180; vLLM, automatic prefix caching | https://raw.githubusercontent.com/vllm-project/vllm/v0.36.0/docs/design/prefix_caching.md
---
::: strip
```fig h=250 alt="Memory reserved in long rows for three people. Most of the reserved cells are empty."
t(180, 26, 'a long row for each', {b:true}); const used = [7, 3, 10];
range(3, r => range(16, c => heat(c < used[r] ? -1 : 0, 1, 62 + (c % 8) * 34, 44 + r * 58 + Math.floor(c / 8) * 24, 34, 24)));
['Asha', 'Ravi', 'Meera'].forEach((n, r) => t(54, 74 + r * 58, n, {a:'end', size:13.5})); t(180, 236, '20 of 48 cells used, room for 3', {c:'soft', size:14});
```
If you reserve the longest possible text for each person, most of the memory stays empty.

```fig h=250 alt="The same memory as numbered pages: each page belongs to whoever needs it, and many are still free."
t(180, 26, 'pages, given when needed', {b:true}); const who = 'AAMRMAMMRAMAMRMMAMAM'.split('').map(x => x);
range(48, i => { const x = 28 + (i % 8) * 38, y = 44 + Math.floor(i / 8) * 28; if (i < 20) { box(x, y, 34, 24, who[i], {fill:{A:'neg', R:'sand', M:'pos'}[who[i]], size:13, r:4}); } else box(x, y, 34, 24, '', {fill:'n', c:'line', r:4}); });
t(180, 236, 'the same 20 cells, 28 are free', {c:'soft', size:14});
```
With pages, the cells of one person need not stand side by side. What nobody uses is free for the next person.
:::

## Reserve or hand out

The [cache](@cache-size) of a conversation grows with each token. Early servers reserved one long piece of memory per person, long enough for the longest possible text. The memory was full while most of it was empty.

Operating systems solved the same problem long ago with **pages**. Cut the memory into pieces of equal size, for example 16 tokens each. Give a person a new page only when the last one is full. A small table remembers which pages belong to whom, in which order. The paper that introduced this for LLMs named it PagedAttention, and built vLLM on it: 2 to 4 times the throughput of the systems before it, at the same latency.

```python run
import random
from corpus import stories
from minnow import tokenizer

PAGE, ROOM, LONGEST = 16, 1280, 128            # sizes in tokens
tok = tokenizer()
texts = [len(tok.encode(s).ids) for s in stories(100, seed=99)]

reserved = ROOM // LONGEST
free, tables = list(range(ROOM // PAGE)), {}
for person, length in enumerate(texts):
    pages = -(-length // PAGE)                 # round up
    if pages > len(free):
        break
    tables[person] = [free.pop(0) for _ in range(pages)]

print("a full row for each:", reserved, "people")
print("with pages:         ", len(tables), "people")
print("pages of person 1:  ", tables[1])
used = sum(texts[p] for p in tables)
held = sum(map(len, tables.values())) * PAGE
print(f"empty inside the pages: {1 - used / held:.0%}")
```

The same memory serves more than twice as many people. What is still lost sits in the last page of each person, which is seldom full.

## Read the same beginning once

Pages allow a second trick. In a company's chat, every conversation starts with the same instructions, perhaps 2,000 tokens of "You are the assistant of ...". Keys and values depend only on the tokens **up to** them. If two texts begin with the same tokens, the first pages of their caches are the same, number for number. So keep one copy, and let both tables point to it. This is **prefix caching**.

How does the server see that a page is already there? It gives each page a name made of its tokens **and the name of the page before**. The same name means the same text from the very beginning.

```python run hl=9-11
from minnow import tokenizer

tok, PAGE = tokenizer(), 8
rules = ("Zoya is a doctor. She helps sick people every day. "
         "Dev is a builder. He builds houses every day. ")
known, pages, reused = {}, 0, 0
for question in ("Asha asks Zoya.", "Ravi asks Dev.", "Tara asks Zoya."):
    ids, name = tok.encode(rules + question).ids, None
    for i in range(0, len(ids) - PAGE + 1, PAGE):       # full pages only
        name = hash((name, tuple(ids[i:i + PAGE])))
        pages += 1
        reused += name in known
        known[name] = True
print(f"{pages} pages needed, {reused} were there already")
```

For the second and the third person, only the end has to be read. Prefix caching saves **reading** time, so the first token comes sooner. It does not make the writing faster.

::: predict Does a shared beginning really give the same answer? Minnow reads the rules once, copies the cache for two people, and compares with reading everything from the start.
```python run
import torch
from minnow import load, tokenizer

torch.set_grad_enabled(False)
m, tok = load(), tokenizer()
rules = tok.encode("Zoya is a doctor. She helps sick people every day.").ids
shared = m.empty_cache(); m(torch.tensor([rules]), shared)
for end in (" Zoya is a", " Then she went"):
    ids = tok.encode(end).ids
    mine = [list(kv) for kv in shared]          # the same tables, not read again
    fast = m(torch.tensor([ids]), mine)[0, -1]
    slow = m(torch.tensor([rules + ids]))[0, -1]
    print(f"{end!r}: next {tok.decode([int(fast.argmax())])!r},",
          f"difference {(fast - slow).abs().max().item():.5f}")
```
---
The two agree up to the last rounding of the numbers. A shared page is not an approximation.
:::

::: trap One changing word at the top
"Today is Thursday, 14:03:27. You are the assistant of ..." The clock changes every second, and it stands **before** everything else. So no page is ever the same, and nothing is reused. Put what never changes first, and what changes last: rules, then documents, then the date, then the question.
:::

In vLLM prefix caching is on by default. Two metrics show whether it works: `vllm:prefix_cache_hits` divided by `vllm:prefix_cache_queries`. SGLang does it too, and calls it the radix cache.

::: exercise What does it save?
A help desk has 2,000 tokens of rules and questions of about 100 tokens. 500 questions arrive in an hour, all while the rules are in the cache. How many tokens must be read with and without prefix caching?
---
Without: 500 x 2,100 = 1,050,000. With: 2,000 once + 500 x 100 = 52,000. That is 20 times less reading. The memory gains too: the rules lie in the cache once, not once for each person.
:::

::: quiz Two prompts differ in their first word, and are the same in the next 3,000. How much can be reused?
- [ ] 3,000 tokens
- [ ] All but one page
- [x] Nothing
---
Every key and value after the first word was calculated with that word in view. Equal tokens are not enough: everything before them must be equal too. That is why the name of a page contains the name of the page before.
:::

::: recap
- Reserving the longest text for each person wastes most of the memory.
- Pages are handed out as the text grows, and lie anywhere.
- Equal beginnings share pages: less reading, a faster first token.
- Put the fixed part of a prompt first.
:::
