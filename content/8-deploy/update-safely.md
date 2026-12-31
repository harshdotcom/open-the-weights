---
title: Change the model without a bad morning
lead: "A new version is better on average and worse for someone. Build a gate that finds the someone, let few people try it first, and keep the way back open."
docs: Canary deployments, Kubernetes | https://raw.githubusercontent.com/kubernetes/website/main/content/en/docs/concepts/workloads/management.md; Rolling back, Kubernetes | https://raw.githubusercontent.com/kubernetes/website/main/content/en/docs/concepts/workloads/controllers/deployment.md
---
::: strip
```fig h=250 alt="Five stages: test, shadow, 5 percent, 50 percent, all. The share of people on the new version grows only at the end."
t(180, 26, 'people on the new version', {b:true});
[['gate', 0], ['shadow', 0], ['few', 5], ['half', 50], ['all', 100]].forEach(([n, v], i) => { const x = 22 + i * 66; path(`M${x} 50h54v140h-54z`, {fill:'card', c:'line'}); if (v) path(`M${x} ${190 - v * 1.4}h54v${v * 1.4}h-54z`, {fill:'pos'}); t(x + 27, 212, n, {size:14}); t(x + 27, v > 20 ? 184 : 176, v + '%', {size:14, mono:true, c:v > 20 ? 'on' : 'soft', free:true}); });
arrow([330, 226], [30, 226], {c:'hot', sw:2}); t(180, 245, 'one step back at any time', {size:14, c:'hot'});
```
Two steps cost no user anything. Then the share grows, and every step can be undone.

```fig h=250 alt="Of 160 questions, 134 are right with both versions, 6 only with the old one, 2 only with the new one, 18 with neither."
t(180, 26, 'the same 160 questions, twice', {b:true});
box(118, 62, 104, 70, '134', {fill:'neg', b:true, size:20}); box(230, 62, 104, 70, '2', {fill:'card', b:true, size:20}); box(118, 140, 104, 70, '6', {fill:'pos', b:true, size:20}); box(230, 140, 104, 70, '18', {fill:'card', b:true, size:20});
t(170, 52, 'old: right', {size:14}); t(282, 52, 'old: wrong', {size:14}); t(108, 102, 'new: right', {a:'end', size:14}); t(108, 180, 'new: wrong', {a:'end', size:14});
t(180, 236, 'look at the warm box, one by one', {size:14, c:'pos'});
```
Minnow before and after storing it in 4 bits. The total hides the warm box: questions that worked yesterday and fail today.
:::

## What is a version?

"The model" is more than its weights. Change the system prompt, the chat template, the number of bits, the engine or its settings, and some answers change. So a version is the list of **all** these things, and you store the list.

```python run
import hashlib, json
from pathlib import Path

def finger(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]

version = {"weights": finger("minnow-chat/model.safetensors"),
           "tokenizer": finger("tokenizer.json"),
           "template": "user/model, 3 special tokens",
           "engine": "minnow.py " + finger("minnow.py"),
           "settings": {"temperature": 0, "max_tokens": 24}}
print(json.dumps(version, indent=2))
```

If a file changes by one bit, its fingerprint changes completely. "Latest" is not a version: tomorrow it can be another file.

## The gate

The first check needs no users. Give the old and the new version the same questions from [your own test](@own-test), and compare **question by question**. Here the plan is to save memory by storing Minnow with [fewer bits](@fewer-bits).

```python run type file=gate.py hl=19-20,23
from corpus import questions
from finetune import ask
from minnow import load, tokenizer

tok, test = tokenizer(), questions()                  # all 40 people, 160 questions

def fewer_bits(bits):
    m, top = load("minnow-chat"), 2 ** (bits - 1) - 1
    for p in m.parameters():
        if p.dim() == 2:
            step = p.data.abs().amax(1, keepdim=True) / top
            p.data = (p.data / step).round() * step
    return m

def results(m):
    return {q: ask(m, tok, q) == right for q, right in test}

def gate(old, new, must):
    broken = [q for q in old if old[q] and not new[q]]
    fixed = [q for q in old if new[q] and not old[q]]
    print(f"right: {sum(old.values())} -> {sum(new.values())}."
          f"  broken {len(broken)}, fixed {len(fixed)}")
    ok = len(broken) <= 0.02 * len(old) + len(fixed) and not set(broken) & set(must)
    print("  must-pass broken:", len(set(broken) & set(must)), "| open the gate:", ok)
    return broken

if __name__ == "__main__":
    must = [q for q, _ in questions(["Asha", "Ravi", "Meera", "Kabir"])]
    today = results(load("minnow-chat"))
    for bits in (8, 4, 3):
        print(bits, "bits ", end="")
        broken = gate(today, results(fewer_bits(bits)), must)
        print("  for example:", broken[:1])
```

With 8 bits nothing changes. With 4 bits the total falls by only 4, but behind it 6 answers broke and 2 were repaired. This gate allows a loss of 2% of the test (3 questions) beyond the repairs, so it stays closed. With 3 bits the model also gets questions wrong that it must never get wrong.

Set these limits **before** you see the result. The list of must-pass questions is short: the ones that would bring a phone call the same day.

## Then with people, a few at first

A test never holds everything people ask. So let real traffic meet the new version slowly.

- **Shadow**: real questions go to both versions. People see only the old answers. You compare speed, length, errors and a sample of the answers.
- **Canary**: a small share of the people gets the new version. The name comes from the birds that warned miners.
- **All**, and the old version stays loaded, or at least on the disk, for some days.

A person must not jump between versions from one question to the next. Use the name to decide, not a coin.

```python run
import hashlib
from corpus import PEOPLE

def on_new(user, share, change="v2"):
    number = int(hashlib.sha256(f"{change}/{user}".encode()).hexdigest(), 16)
    return number % 100 < share

for share in (0, 5, 25, 50, 100):
    people = [p for p in PEOPLE if on_new(p, share)]
    print(f"{share:3}%: {len(people):2} of 40, first: {', '.join(people[:4])}")
```

With only 40 people a group can miss its share: 50% gave 15 people, not 20. What matters is that everybody who was in the 5% group is also in the 25% group. To go back, set the share to 0. No file has to move, and that is why the old version must still be there.

::: predict 2% of the answers are bad today. The new version has 4%. How many canary answers must you check to see it?
```python run
import random
r = random.Random(0)
for n in (50, 200, 1000):
    worse = 0
    for _ in range(1000):
        old = sum(r.random() < 0.02 for _ in range(n))
        new = sum(r.random() < 0.04 for _ in range(n))
        worse += new > old
    print(f"{n:4} answers each: the new one looks worse in {worse / 10:.0f}% of the tries")
```
---
Twice as many mistakes is a lot, and still 50 answers show it only 6 times in 10. A coin would say "worse" 5 times in 10. A canary finds big damage quickly and small damage late. Small damage is the work of the gate.
:::

::: trap Two changes on one day
New weights, a new engine version and a better system prompt, all on Friday evening. On Saturday something is wrong, and nobody knows which one it was. Change one thing, watch it for a day, then change the next.
:::

::: exercise Write the way back
Write down, in order, what you do when the canary group reports nonsense. It must be possible in five minutes, by someone who did not build the system.
---
1. Set the share to 0. 2. Send one of the fixed questions to the service and check that the old version answers. 3. Save the version list, the time and ten bad answers. 4. Tell the people concerned. 5. Add the bad cases to the test, so that the gate stops them next time. Try it once on a quiet day, before you need it.
:::

::: quiz The new version is right on 90% of the test, the old one on 88%. What do you check before you open the gate?
- [ ] Nothing, higher is better
- [x] Which questions worked before and fail now
- [ ] Whether the new file is smaller
---
Two percent more can be twelve fixed and ten broken. If one of the ten is the question that brings your customers, the better average is worse.
:::

::: recap
- A version is weights, template, prompt, engine and settings together.
- Compare question by question. Broken ones matter more than the average.
- Shadow, a few, half, all. People stay on their side.
- Keep the old version ready, and practise going back.
:::
