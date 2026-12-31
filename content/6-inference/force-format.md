---
title: Only allowed words
lead: "A program can make it impossible for a model to write broken JSON or an answer that is not on your list. It takes one line before the choice of the token."
docs: vLLM, structured outputs | https://raw.githubusercontent.com/vllm-project/vllm/v0.36.0/docs/features/structured_outputs.md
---
::: strip
```fig h=250 alt="After One morning, the model offers many first pieces of names, and seven are drawn. Only the pieces that begin Asha, Dev and Kabir are allowed, the others are crossed out."
t(180, 26, 'One morning, ...', {b:true, c:'sand', size:17});
const p = [['" "', 10.5, 0], ['M', 7.4, 0], ['A', 7.1, 1], ['G', 5.9, 0], ['Ra', 5.7, 0], ['D', 5.0, 1], ['K', 4.9, 1]]; bars(30, 36, p.map(([l, v, ok]) => [l, v, ok ? 'hot' : 'line']), {lw:50, w:150, rh:26, mono:true, fmt:v => v.toFixed(1) + '%'});
p.forEach(([, , ok], i) => ok ? tick(316, 49 + i * 26) : cross(316, 49 + i * 26)); t(180, 236, 'allowed: Asha, Dev, Kabir', {c:'soft', size:14});
```
Seven of the 512 pieces. Before the choice, the program looks at each one. May it stand here? If not, its probability becomes zero.

```fig h=250 alt="After the mask only three pieces are left: A 42 percent, D 29 percent, K 29 percent."
t(180, 26, 'after the mask', {b:true, size:17}); bars(30, 60, [['A', 41.8, 'hot'], ['D', 29.46, 'hot'], ['K', 28.8, 'hot']], {lw:50, w:190, rh:42, mono:true, fmt:v => Math.round(v) + '%'}); t(180, 222, 'the model still decides,\nbut only between these', {c:'soft', size:14});
```
What is left is shared out again to make 100%. The model chooses as always, from a shorter list.
:::

## Minus infinity

You can write "answer only with JSON" into the prompt. A good model obeys most of the time. For a program that reads the answer, most of the time is not enough: one friendly "Sure, here is your JSON:" and it crashes.

But remember [how a token is chosen](@sampling): the model gives a score to **every** token, and your program picks. So your program can remove what it doesn't want. Set those scores to minus infinity, and the [softmax](@softmax) turns them into exactly zero. The model itself is not changed and not asked.

```python run file=choose.py hl=11-13
import torch

@torch.no_grad()
def choose(m, tok, ids, choices):
    """Write one of the choices, and nothing else."""
    left, out = [tok.encode(c).ids for c in choices], []
    while not any(c == out for c in left):
        scores = m(torch.tensor([ids + out]))[0, -1]
        # what may come next, if we want to end at a choice?
        allowed = {c[len(out)] for c in left}
        mask = torch.full_like(scores, float("-inf"))
        mask[list(allowed)] = 0
        out.append(int((scores + mask).argmax()))
        left = [c for c in left if c[:len(out)] == out]
    return tok.decode(out)

if __name__ == "__main__":
    from minnow import load, tokenizer, say
    m, tok = load(), tokenizer()
    start = "One morning,"
    print("free:  ", say(m, tok, start, 3))
    names = [" Asha", " Dev", " Kabir"]
    print("forced:", start + choose(m, tok, tok.encode(start).ids, names))
```

Words are made of several tokens, so the list of allowed tokens is new at every step. After " A", only "sha" may follow.

## From a list to a form

A list is the simplest rule. The same trick works with any rule that can say, at each point, what may come next. A **grammar** for JSON says: after `{` comes a quote or `}`, after a key comes a colon, and so on. The program keeps track of its place in the grammar and masks everything else.

Much of a form isn't a choice at all. Brackets, quotes and field names are fixed. The program can write them itself, and ask the model only for the values.

```python run with=choose.py
import json
from choose import choose
from corpus import COLOUR, WORK
from minnow import load, tokenizer

m, tok = load("minnow-chat"), tokenizer()

def card(name):
    def value(start, options):
        ids = tok.encode(f"{name} {start}").ids
        return choose(m, tok, ids, [" " + o for o in options]).strip()
    return {"name": name, "work": value("is a", WORK),
            "colour": value("wears a", COLOUR)}

for name in ("Zoya", "Dev", "Kabir"):
    print(json.dumps(card(name)))
```

Three answers that any program can read, and the facts are right. Real servers do this for you. In vLLM you send a list of choices, a pattern or a JSON schema with the request:

```python plain gpu
# client: an OpenAI client that points at your server
completion = client.chat.completions.create(
    model=model,
    messages=[{"role": "user", "content":
               "Classify this sentiment: vLLM is wonderful!"}],
    extra_body={"structured_outputs": {"choice": ["positive", "negative"]}},
)
```

::: predict Now force the value directly inside the JSON text: the model sees the question, then `{"name": "Zoya", "work": "`, and must choose a job. What happens?
```python run with=choose.py
from choose import choose
from corpus import WORK
from finetune import chat
from minnow import load, tokenizer

m, tok = load("minnow-chat"), tokenizer()
for name in ("Zoya", "Dev", "Kabir"):
    begun = '{"name": "%s", "work": "' % name
    ids = chat(tok, f"What is the work of {name}?") + tok.encode(begun).ids
    print(begun + choose(m, tok, ids, list(WORK)) + '"}')
```
---
Everybody is a tailor. The JSON is perfect and the content is nonsense. Minnow has never seen JSON, so behind that text it has no idea what should come, and the mask forces it to say something anyway.
:::

::: trap Valid is not true
A mask guarantees the **form**. It can even hide a problem: a model that wanted to say "I don't know" is pushed into one of your choices. Three habits help. Describe the form in the prompt too, so that the model expects it. Offer an exit, such as `"unknown"`. And check the content with [your own test](@own-test).
:::

::: exercise A fairer choice
"A" had 7.1% above, because Asha, Anu and Arun all begin with it. The mask looks at one token at a time, so it can prefer a common beginning. Calculate the probability of each **whole** name after "One morning," instead: multiply the probabilities of its tokens.
---
```python run
import torch
from minnow import load, tokenizer

torch.set_grad_enabled(False)
m, tok = load(), tokenizer()
start = tok.encode("One morning,").ids
for name in (" Asha", " Dev", " Kabir"):
    ids = tok.encode(name).ids
    chance = m(torch.tensor([start + ids]))[0].softmax(-1)
    p = 1.0
    for i, t in enumerate(ids):
        p *= chance[len(start) - 1 + i, t].item()
    print(f"{name}: {p:.3f}")
```
Asha is still first, but the lead is smaller: 2.5% against 2.1% for Dev. For a decision between labels, compare whole labels when you can.
:::

::: quiz What does a mask change?
- [ ] The weights of the model
- [ ] The prompt, by adding rules to it
- [x] The scores, after the model and before the choice
---
The model calculates exactly as before. Only then are the scores of forbidden tokens set to minus infinity.
:::

::: recap
- The program that picks the token can forbid any token.
- A list, a pattern or a JSON schema decides at each step what is allowed.
- The form is then guaranteed. The content is not.
- Let the model expect the form, and give it a way to say "unknown".
:::
