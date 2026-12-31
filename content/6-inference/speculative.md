---
title: Guess ahead, check at once
lead: "A small model guesses the next few tokens, and the large one checks them all in a single pass. The text stays the same, and most passes give more than one token."
docs: Fast Inference from Transformers via Speculative Decoding | https://arxiv.org/abs/2211.17192; EAGLE | https://arxiv.org/abs/2401.15077; vLLM, speculative decoding | https://raw.githubusercontent.com/vllm-project/vllm/v0.36.0/docs/features/speculative_decoding/README.md
---
::: strip
```fig h=250 alt="A small fish guesses four tokens. A whale checks them in one pass: three are right, the fourth is wrong and is replaced."
minnow(52, 46, .9); t(96, 51, 'guesses, one by one', {a:'start', c:'pos', size:14});
[' went', ' to', ' the', ' hill'].forEach((s, i) => tokens(16 + [0, 74, 126, 188][i], 78, [s], {size:14}));
[[44, 1], [100, 1], [150, 1], [209, 0]].forEach(([x, ok]) => ok ? tick(x, 130) : cross(x, 130)); tokens(181, 150, [' well'], {hl:[0], size:14}); t(248, 170, 'corrected', {a:'start', c:'hot', size:14});
whale(100, 206, .52); t(166, 214, 'checks all four at once', {a:'start', c:'neg', size:14});
```
The small one guesses four tokens. One pass of the large one shows that three are right, and gives the correct fourth.

```fig h=250 alt="Bars: without guessing 40 passes of the large model for 40 tokens. With a weak draft 26, with a better one 14, with a good one 11."
t(180, 28, 'passes for 40 tokens', {b:true});
bars(8, 48, [['no guesses', 40, 'neg'], ['weak draft', 26, 'pos'], ['better', 14, 'pos'], ['good', 11, 'pos']], {lw:100, w:200, rh:40, size:14.5}); t(180, 230, 'Minnow, checked by itself', {c:'soft', size:13.5});
```
Measured below. The better the guesses, the fewer passes the large model needs.
:::

## Checking is cheaper than writing

[Writing](@two-phases) is slow because each pass brings one token, although the cores could do hundreds. [Batching](@batching) fills them with other people. But what if you are alone?

Then give the model several tokens **of your own text**. You don't have them yet, so guess them. A small model, the **draft**, writes 3 to 5 tokens quickly. The large model reads all of them in one pass, exactly as it reads a prompt. That pass tells at every position what the large model itself would have written. As long as the guesses agree, they stand. At the first difference, take the large model's token and throw the rest away.

Even in the worst case, when the first guess is wrong, the pass still gives one correct token. So you never get fewer tokens per pass than before.

```python run hl=15-19
import torch
from minnow import load, tokenizer

torch.set_grad_enabled(False)
tok, large = tokenizer(), load()
start = tok.encode("One morning, Asha").ids

def speculate(draft, guesses, n=40):
    ids, passes, right = list(start), 0, 0
    while len(ids) < len(start) + n:
        trial = list(ids)
        for _ in range(guesses):
            t = int(draft(torch.tensor([trial]))[0, -1].argmax())
            trial.append(t)
        says = large(torch.tensor([trial]))[0].argmax(-1).tolist()
        ok = 0
        while ok < guesses and trial[len(ids)] == says[len(ids) - 1]:
            ids.append(trial[len(ids)]); ok += 1
        ids.append(says[len(ids) - 1])         # one more for free
        passes += 1; right += ok
    return ids[:len(start) + n], passes, right / (passes * guesses)

plain = large.write(start, 40, stop=-1)
print("alone: 40 passes for 40 tokens")
for name in ("step-50", "step-200", "step-1000"):
    ids, passes, share = speculate(load("checkpoints/" + name), 3)
    print(f"{name:9} {passes} passes, {share:.0%} of guesses right,",
          "same text:", ids == plain)
```

The drafts are younger copies of Minnow, from [its training](@train-minnow). Even the weak one from step 50 leaves the text unchanged: a bad draft costs time, never quality. (To keep the code short, nothing is cached here, and these drafts are as large as Minnow itself. So the run counts passes, and does not show a gain in time.)

## When is it worth it?

The draft costs time too. Count in units of one pass of the large model.

::: hand Gain or loss?
A pass of the large model takes 20 ms, and checking 4 guesses takes about the same. The draft needs 1.5 ms for each guess. On average 2.5 of the 4 guesses are right. How many tokens per second, with and without?
---
Without: 1 token in 20 ms = 50 tokens a second.

With: one round takes 20 + 4 x 1.5 = 26 ms and gives 2.5 + 1 = 3.5 tokens. That is 3.5 / 0.026 = **135 tokens a second**, 2.7 times faster. If only 0.3 guesses are right, it gives 1.3 / 0.026 = 50: nothing gained.
:::

The papers report a similar order: 2 to 3 times faster in the first paper, and 2.7 to 3.5 times lower waiting time on a 70B chat model with EAGLE. The gain is largest on easy text, like code and fixed phrases, where guesses are often right.

::: trap Turning it on for a full server
Guessing uses cores that would otherwise wait. In a large batch they do not wait: other people use them. Then the thrown-away guesses take work from real answers. vLLM's documentation says that it helps most at low to medium traffic. Measure at **your** load.
:::

## Who guesses?

- **A small model of the same family**, with the same tokenizer. The guesses are token numbers, so both must mean the same by them.
- **Extra heads on the large model** (EAGLE, Medusa, MTP). They read the large model's inner state, which helps them to guess, and they need no second model.
- **The text itself** (n-gram). If the last two words stood in the prompt already, guess what followed them there. Free, and very good for summaries and for editing code.

```sh plain gpu
$ vllm serve Qwen/Qwen3-4B-Thinking-2507 -tp 1 --max-model-len 2048 \
    --speculative-config '{"model": "Qwen/Qwen3-0.6B", "num_speculative_tokens": 5, "method": "draft_model"}'
```

::: note And when the model picks by chance?
With [sampling](@sampling) there is no single right token to compare with. The method then accepts a guess with a probability that is calculated from both models, chosen so that the final text has **exactly** the distribution of the large model. The first paper proves it.
:::

::: exercise More guesses, or fewer?
Change the 3 guesses to 8 for `step-200`. Do you save more passes? What does the share of right guesses do?
---
```python run
import torch
from minnow import load, tokenizer

torch.set_grad_enabled(False)
large, draft = load(), load("checkpoints/step-200")
start = tokenizer().encode("One morning, Asha").ids
true = large.write(start, 60, stop=-1)
for guesses in (1, 3, 8):
    at, passes, made = len(start), 0, 0
    while at < len(start) + 40:
        trial = true[:at]
        for _ in range(guesses):
            trial.append(int(draft(torch.tensor([trial]))[0, -1].argmax()))
        while at < len(trial) and trial[at] == true[at]:
            at += 1
        at += 1; passes += 1; made += guesses
    print(f"{guesses} guesses: {passes:2} large passes, {made:3} draft passes")
```
Few. From 1 to 3 guesses, 8 large passes disappear. From 3 to 8 only 2 more do, but the draft runs 96 times instead of 42. The share of right guesses falls from two thirds to one third: 31 of 96. The first wrong guess ends the round, so late guesses are rarely used. Start with 3 to 5.
:::

::: quiz The draft model is very bad and nearly every guess is wrong. What happens to the answer?
- [ ] It gets worse, because wrong guesses slip in
- [x] It stays the same, and comes later than without guessing
- [ ] The server stops with an error
---
Every token is checked by the large model before it counts. A bad draft can only waste time.
:::

::: recap
- One pass can check many tokens, but write only one. So guess, then check.
- Right guesses are free tokens. After the first wrong one, take the large model's token.
- The text is exactly what the large model would have written.
- It helps one person or a quiet server. A full server gains little.
:::
