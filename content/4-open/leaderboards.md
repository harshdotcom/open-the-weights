---
title: How far to trust a leaderboard
lead: "Rankings help you make a short list. They do not choose for you. You make Minnow score 100% on a test it understands nothing of, and see why."
docs: The Leaderboard Illusion | https://arxiv.org/abs/2504.20879; Why OpenAI left SWE-bench Verified | https://openai.com/index/why-we-no-longer-evaluate-swe-bench-verified/; Artificial Analysis, method | https://artificialanalysis.ai/methodology/intelligence-benchmarking
---
::: strip
```fig h=270 alt="Minnow scores 100 percent on the published questions it was trained on and 0 percent on new questions of the same kind."
t(180, 28, 'the same model, the same day', {b:true}); line(50, 222, 320, 222, {c:'soft'});
box(78, 62, 84, 160, '100%', {fill:'hot', b:true, size:22}); path('M208 219h84v3h-84z', {fill:'pos', c:'n'}); t(250, 208, '0%', {b:true, size:22, c:'pos'});
t(120, 244, 'questions it\nhad seen', {size:14}); t(250, 244, 'new questions,\nsame kind', {size:14});
```
A test that was in the training data measures memory. This is a real result, and you run it below.

```fig h=270 alt="27 dots are the scores of the same model on 27 tries. Most lie near 60 percent, the best is at 67."
const S = [64, 61, 54, 57, 57.5, 61.5, 59.5, 60.5, 63.5, 64, 63.5, 59, 63, 56.5, 52.5, 61, 62.5, 58.5, 59, 61, 54.5, 65, 67, 55.5, 58, 62, 57], Y = v => 225 - (v - 50) * 9.5;
t(180, 28, '27 tries, one shown', {b:true}); line(48, Y(60), 340, Y(60), {dash:true, c:'neg'}); t(42, Y(60) + 5, '60', {a:'end', size:14, c:'neg'}); t(42, Y(67) + 5, '67', {a:'end', size:14, c:'hot'});
S.forEach((v, i) => dot(58 + i * 10.4, Y(v), v === 67 ? 7 : 4, v === 67 ? 'hot' : 'soft')); t(180, 256, 'the model really knows 60%', {size:14, c:'soft'});
```
Try often and publish the best result: the score goes up, the model does not.
:::

## Two ways a score lies

**The questions leaked.** Benchmarks are public, and models read the public internet. Here are eight "exam questions" about two people, used by mistake as training data. Then the model gets twenty questions of the same kind about others.

```python run
import torch
from corpus import questions
from finetune import chat, score, train
from minnow import load, tokenizer

torch.manual_seed(0)
model, tok = load(), tokenizer()
exam = questions(["Asha", "Ravi"])
fresh = questions(["Meera", "Kabir", "Zoya", "Dev", "Tara"])

train(model, [chat(tok, q, a) for q, a in exam], steps=150)
print(f"published exam ({len(exam)} questions): {score(model, tok, exam):.0%}")
print(f"new questions ({len(fresh)}):         {score(model, tok, fresh):.0%}")
```

This is called **contamination**. It is not only a school example. In February 2026 OpenAI [stopped using](https://openai.com/index/why-we-no-longer-evaluate-swe-bench-verified/) SWE-bench Verified, a famous coding test. It reported that every leading model it tried could repeat the original solution, or the exact text of the task, for some of the problems. It also checked 138 problems that one of its models did not solve reliably, and found faults in the tests or the descriptions of 59.4% of them.

**Only the best try is shown.** Even an honest test has luck in it. Take a model that truly knows 60%, and let it sit the exam 27 times.

```python run
import random

r = random.Random(1)
tries = []
for _ in range(27):
    right = sum(r.random() < 0.60 for _ in range(200))     # 200 questions
    tries.append(100 * right / 200)
print(f"average {sum(tries) / 27:.1f}%, best {max(tries):.1f}%")
```

Why 27? The paper [The Leaderboard Illusion](https://arxiv.org/abs/2504.20879) counted 27 private versions that Meta tested on one popular board (Arena, in the table below) before it showed Llama 4. It also found that Google and OpenAI received about 19% and 20% of the board's data, while 83 open-weight models together received about 30%.

## What each board measures

State of our reading on 31 December 2026.

| Board | What happens there | Use it for | Weak side |
|---|---|---|---|
| **Arena** ([arena.ai](https://arena.ai), once LMArena) | people vote for one of two hidden answers | tone, general chat | what people like is not always correct |
| [Artificial Analysis](https://artificialanalysis.ai/methodology/intelligence-benchmarking) | four equal parts: knowledge work, coding, science, general | a first overview | mostly English, partly graded by AI; versions cannot be compared |
| [LiveBench](https://livebench.ai/) | long practical tasks: slides, reports, bug fixes | office work and code | says it is free of contamination, does not explain how on the page we read |
| [SWE-bench](https://www.swebench.com/) | real problems from GitHub | code | the old "Verified" part, see above |
| [HELM](https://crfm.stanford.edu/helm/) (Stanford) | many measures, all data open | to see how testing is done | says itself that it is incomplete |
| [Indic LLM Arena](https://ai4bharat.iitm.ac.in/blog/indic-llm-arena/) (IIT Madras) | blind votes on Indian languages and mixed prompts such as Hinglish | Indian languages | young, needs votes; we did not see its present ranking |

We did not read the present top ten of any board for this lesson, so none is printed here. It would be old within weeks.

## A way to use them

1. Write down your job in one sentence.
2. Choose **two** boards that test something close to it. One board alone shows you the taste of one judge.
3. Ignore small gaps. Ignore models that you cannot run or may not use.
4. Take the three or four names that do well on both. That is your short list.
5. Close the boards and run [your own test](@own-test).

::: trap Comparing numbers from two model pages
One maker lets the model think for a long time, another counts the best of several answers, a third uses an easier version of the test with the same name. Numbers from two different pages are not a race. Compare only numbers that one independent tester measured in one way.
:::

::: exercise Which board, which doubt?
You want a model that answers customers in Hinglish. A maker writes: "Number 1 on a coding benchmark, 81%." What is wrong with choosing by this number, and where do you look?
---
The number measures another job, it comes from the maker, and you do not know whether the test was in the training data. The Indic LLM Arena is closest to the job, if it has enough votes. Then collect 20 real customer messages and test the short list yourself.
:::

::: quiz A new model has 3 points more than another on one public test. What do you conclude?
- [ ] It will be better for your job
- [ ] The other model is out of date
- [x] Very little: luck, leaked questions or other settings can make 3 points
---
In the example above, luck alone lifted the best of 27 tries by 7 points. Look for large gaps, on two boards, and then test.
:::

::: recap
- Public questions leak into training data. Then a score measures memory.
- The best of many tries looks better than the model is.
- Each board measures one thing. Use two that are close to your job.
- A board makes the short list. Your own questions make the decision.
:::
