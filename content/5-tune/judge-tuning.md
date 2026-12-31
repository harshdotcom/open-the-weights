---
title: Did it really get better?
lead: "A tuned model almost always looks better to the person who tuned it. Here you test it so that the answer is worth believing: untouched questions, an honest margin, and a list of what got worse."
docs: OpenAI, fine-tuning best practices | https://developers.openai.com/api/docs/guides/fine-tuning-best-practices.md; TRL, SFT trainer | https://raw.githubusercontent.com/huggingface/trl/v1.21.0/docs/source/sft_trainer.md
---
::: strip
```fig h=270 alt="A score of 80 percent with its margin: from 38 to 96 percent with 5 questions, 67 to 89 percent with 50, 76 to 83 percent with 500."
t(180, 24, '80% right, but how sure?', {b:true});
const X = v => 96 + v * 2.3;
[[0,'0'],[50,'50'],[100,'100%']].forEach(([v, l]) => { line(X(v), 46, X(v), 204, {c:'line'}); t(X(v), 224, l, {size:13, c:'soft', mono:true}); });
[[5, 38, 96], [50, 67, 89], [500, 76, 83]].forEach(([n, lo, hi], i) => { const y = 74 + i * 52; t(84, y + 5, n + ' asked', {a:'end', size:14}); box(X(lo), y - 11, X(hi) - X(lo), 22, '', {fill:'neg', r:4}); dot(X(80), y, 6, 'hot'); });
t(180, 254, 'the true value is most likely inside the bar', {size:13.5, c:'soft'});
```
Five questions say almost nothing. With 50 you see large differences only. This is arithmetic, and holds for any model.

```fig h=270 alt="Of 120 questions, 49 are right in both models, 51 wrong in both, 14 only right in the new one, 6 only right in the old one."
t(180, 24, 'old model against new model', {b:true});
box(96, 62, 118, 72, '49', {fill:'n', c:'line', size:20}); box(218, 62, 118, 72, '6', {fill:'neg', size:24, b:true}); box(96, 138, 118, 72, '14', {fill:'pos', size:24, b:true}); box(218, 138, 118, 72, '51', {fill:'n', c:'line', size:20});
t(155, 52, 'new: right', {size:13, c:'soft'}); t(277, 52, 'new: wrong', {size:13, c:'soft'}); t(86, 94, 'old:\nright', {a:'end', size:13, c:'soft'}); t(86, 170, 'old:\nwrong', {a:'end', size:13, c:'soft'});
t(180, 236, '14 gained, 6 lost', {b:true}); t(180, 257, '100 of 120 say nothing about the change', {size:13, c:'soft'});
```
Two real models of this lesson on the same 120 questions. Only the coloured squares tell you about the change.
:::

## Three piles of questions

Before you train, split your rows into three piles, and never move a row from one to another.

- **Training**: the model learns from these.
- **Validation**: you look at these to choose [settings](@tuning-settings) and the [moment to stop](@read-curves).
- **Test**: you open this pile once, at the end.

Why not test on the validation pile? You tried ten settings and kept the one that did best there. Part of its lead is luck, and you selected for luck. The test pile has not been used for any choice, so it still tells the truth.

Split by the thing that must be new. For Minnow that is the **person**: no question about Dev is in the training pile, in any wording. For support mail it may be the customer, or the month.

## Count, and add the margin

If answers can be right or wrong, count. Then say how sure you are. With few questions, the same model would get a different score on another set of the same kind. The **95% interval** is the range that fits the count.

```python run file=judge.py
from math import sqrt

def interval(right, n, z=1.96):
    """Wilson's 95% interval for a share, in percent."""
    p, k = right / n, z * z / n
    mid = (p + k / 2) / (1 + k)
    half = z * sqrt(p * (1 - p) / n + k / (4 * n)) / (1 + k)
    return round(100 * (mid - half)), round(100 * (mid + half))

if __name__ == "__main__":
    for right, n in ((4, 5), (40, 50), (400, 500)):
        low, high = interval(right, n)
        print(f"{right} of {n} right: 80%, between {low}% and {high}%")
```

::: idea Before you trust a difference
With 50 questions, 80% against 74% is no result. Get more questions, or a larger difference.
:::

## Old against new, question by question

There is a sharper tool than two separate scores: ask both models the **same** questions, and look only at those where they differ. Here the old model is `minnow-chat`. The new one is a LoRA, trained in a few seconds. The test has ten people, four facts each, in three wordings.

```python run with=judge.py
import torch
from finetune import add_lora, ask, chat, train
from judge import interval
from make_chat import HELD, SEEN, pairs
from minnow import load, tokenizer

tok, test = tokenizer(), pairs(HELD)
torch.manual_seed(0)
new = add_lora(load(), ("q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"), 4, 8)
train(new, [chat(tok, q, a) for q, a in pairs(SEEN)], 300, 1e-3)

a = [ask(load("minnow-chat"), tok, q) == right for q, right in test]
b = [ask(new, tok, q) == right for q, right in test]
for name, r in (("old", a), ("new", b)):
    low, high = interval(sum(r), len(r))
    print(f"{name}: {sum(r)} of {len(r)} = {sum(r) / len(r):.0%}"
          f"   ({low}% to {high}%)")
gained = [t for t, x, y in zip(test, a, b) if y and not x]
lost = [t for t, x, y in zip(test, a, b) if x and not y]
print("gained", len(gained), " lost", len(lost))
for q, right in lost[:3]:
    print("  lost:", q, "->", ask(new, tok, q))
```

The two intervals overlap widely, so the scores alone decide nothing. The pairs say more: 14 gained, 6 lost. If the change were pure luck, each of the 20 would fall on either side like a coin.

::: hand Is 14 against 6 luck?
Toss a coin 20 times. How often do you get 14 or more heads, or 14 or more tails? The chance for 14 or more on one side is 5.8%.
---
Both sides together: 2 × 5.8% = **11.5%**. So luck alone gives such a difference about once in nine tries. It points to the new model, but it is no proof. A common limit is 5%. For 20 changed answers that needs 15 against 5.

There is one more catch. The three wordings of a question go right or wrong together, so these 120 are really fewer than 120 independent questions. The true margin is wider still.
:::

Read the lost ones. They are called **regressions**. If one of them is a question that your users ask every day, the average does not matter.

## When there is no single right answer

A summary cannot be checked with `==`. In this order:

1. **Check what a program can check**: valid JSON, length, language, forbidden words, a number that must appear.
2. **Compare blind.** Show a person both answers in random order, without names, and ask "which one would you send?" Fifty such pairs take less than an hour.
3. **Let a strong model judge**, for large numbers. It has habits: judge models tend to like the first answer, the longer one, and texts in their own style. So ask in both orders, count only votes that agree, and compare 30 of its votes with your own. If they often differ from yours, repair the instruction before you use it.

```text
Question: {question}
Answer 1: {one}
Answer 2: {two}
Which answer is correct and could be sent to a customer as it is?
Length does not matter. Reply with 1, 2 or "same".
```

::: trap Testing against nothing
"The tuned model scores 78%" has no meaning alone. Always run three on the same test: the tuned model, the model **before** tuning with your best prompt, and a larger model with the same prompt. Sometimes the second is already good enough, and the work of tuning can be saved.
:::

::: exercise How many questions do you need?
You expect about 80% right and want a margin of about plus or minus 5 points. Try a few sizes with `interval`.
---
```python run with=judge.py
from judge import interval

for n in (100, 200, 250, 400):
    low, high = interval(round(0.8 * n), n)
    print(n, "questions:", low, "to", high)
```
About 250. To halve the margin you need four times as many, because it shrinks with the square root of the number.
:::

::: quiz Version A scores 41 of 50, version B 44 of 50, on the same questions. B is right in 4 where A is wrong, and wrong in 1 where A is right. What do you conclude?
- [ ] B is better, 88% beats 82%
- [x] Not decided yet, five changed answers are too few
- [ ] Both are equal, so take the cheaper one
---
Four against one happens by luck easily (a coin gives a split at least this uneven 37.5% of the time). Ask more questions of the kind where they differ.
:::

::: recap
- Three piles: training, validation for choices, test for the end.
- A score needs its margin. With 50 questions it is about ten points to each side.
- Compare two models on the same questions, count gained and lost, read the lost.
- Always include the untuned model with a good prompt.
:::
