---
title: Do you need to tune at all?
lead: "Fine-tuning changes how a model behaves. It is a poor way to give it fresh facts, and it is rarely the first thing to try."
docs: Fine-tuning best practices (OpenAI) | https://developers.openai.com/api/docs/guides/fine-tuning-best-practices.md; LIMA: Less Is More for Alignment | https://arxiv.org/abs/2305.11206
---
::: strip
```fig h=280 alt="A staircase of five steps: clear prompt, examples in the prompt, give it the right text, a bigger model, fine-tune."
const s = ['a clearer prompt', 'examples in the prompt', 'give it the right text', 'try a bigger model', 'fine-tune'];
s.forEach((l, i) => box(8 + i * 36, 214 - i * 46, 192, 38, l, {fill: i === 4 ? 'hot' : 'card', size:14.5, b: i === 4}));
t(12, 30, 'most work', {a:'start', size:13, c:'soft'}); arrow([24, 196], [24, 44], {c:'soft'});
t(12, 272, 'try this first', {a:'start', size:13, c:'soft'});
```
Climb only as far as you must. Each step costs more work or money than the one below it, and you can stop as soon as your test is passed.

```fig h=280 alt="A model with two needs: facts come from the prompt, behaviour comes from tuning."
box(16, 24, 150, 58, 'what it says', {fill:'neg', b:true, sub:'facts, prices, news'}); box(194, 24, 150, 58, 'how it says it', {fill:'pos', b:true, sub:'form, tone, habit'});
arrow([91, 86], [91, 124]); arrow([269, 86], [269, 124]);
box(16, 128, 150, 58, 'put it in the prompt', {size:14, sub:'change it any day'}); box(194, 128, 150, 58, 'put it in the weights', {size:14, sub:'by fine-tuning'});
arrow([91, 190], [150, 232]); arrow([269, 190], [210, 232]); t(180, 256, 'one good answer', {b:true});
```
Two different problems, two different cures. Many projects need both.
:::

## First, ask in a way the model knows

**Fine-tuning** means: take a trained model, show it examples of what you want, and let training move its weights a little further. It works, and the rest of this part shows you how. But look at what Minnow does before anyone touches a weight.

```python run
from minnow import load, tokenizer, say

model, tok = load(), tokenizer()
for prompt in ["What is the work of Zoya?", "Zoya is a"]:
    print(repr(say(model, tok, prompt, 9)))
```

The first prompt fails. The second gives the right answer. The model knew the fact all along. It has read only stories, never a question, so a question leads nowhere. A better prompt repaired this in a second, for free.

Large models are the same in a milder form. So write your [small test](@own-test) first, then climb the staircase and run the test on every step.

| What goes wrong | Try |
|---|---|
| It misunderstands the task | say it more clearly, show two or three examples in the prompt |
| It doesn't know your prices, documents or news | find the right text and put it in the prompt. This is called retrieval, or RAG |
| It knows the answer but the form, tone or length keeps drifting | fine-tune |
| One narrow job, a million times a day, and the large model is too dear | fine-tune a small model for it |
| Your prompt has grown to pages of rules and examples | fine-tune, so the rules live in the weights |
| The task is too hard even with a perfect prompt | a bigger or a [thinking](@thinking-models) model |

## What tuning gives, and what it doesn't

`minnow-chat` is the same model after fine-tuning on questions and answers. Nina does not live in Neelpur, and no text ever mentioned her.

::: predict What does the tuned model say about Nina?
```python run
from minnow import load, tokenizer
from finetune import ask

chat, tok = load("minnow-chat"), tokenizer()
for q in ["What is the work of Zoya?", "What is the work of Nina?",
          "Nina is a tailor. What is the work of Nina?",
          "What is the capital of France?"]:
    print(q, "->", ask(chat, tok, q))
```
---
Zoya's job is right. For Nina it answers about **Nila**, the nearest name it knows, and the second time "Nila is a tailor" is not taken from the prompt: Nila really is a tailor in the stories. For France it names a man from the village.

Tuning gave Minnow the **form** of an answer. It did not give it new facts. It did not teach it to say "I don't know" either, because no example showed that. A larger model can use a fact that you put in the prompt. Minnow is too small even for that.
:::

A paper called LIMA points the same way. Its authors tuned a model of 65 billion weights on only 1,000 chosen examples, and it learned to answer well. They conclude that almost all knowledge comes from [pretraining](@training-data), and that tuning mostly teaches the model how to use it. Facts can be trained in, with far more text and care: see [Teach it something new](@new-knowledge).

::: idea The rule to keep
Behaviour goes into the weights. Facts that change go into the prompt.
:::

::: trap Tuning on the price list
A shop trains a model on this month's prices. Next month the model still says the old ones, with full confidence, and there is no line in the weights that you could open and correct. A price list in a file is corrected in a minute.
:::

::: exercise Sort five wishes
For each one choose: prompt, retrieval or fine-tuning. (a) Answer from our leave policy, which changes twice a year. (b) Always answer in our JSON form, 200,000 times a day, on a small cheap model. (c) Write shorter answers. (d) Sort letters into 40 types that only our office uses, with 5,000 old letters already sorted. (e) Say what a parcel is doing now.
---
(a) Retrieval: the text changes, and you want to show where the answer came from. (b) Fine-tuning a small model, perhaps with a [forced format](@force-format). (c) Ask for it in the prompt first. (d) Fine-tuning: a narrow task with good examples that already exist. (e) Neither: a parcel's place is live data, so the program must look it up and put it in the prompt.
:::

::: quiz A support bot gives correct answers, but it writes long essays although the prompt says "two sentences". What fits best?
- [ ] Retrieval, because it needs more knowledge
- [x] Fine-tuning on good short answers
- [ ] Pretraining a new model
---
The knowledge is there. The habit is wrong, and the prompt did not cure it. A set of well-written short answers is exactly the kind of data fine-tuning learns from.
:::

::: recap
- Write a test, then try prompt, examples, retrieval, perhaps a bigger model, and then tuning.
- Tuning is good at form, tone and narrow repeated tasks.
- Tuning is poor at fresh facts, and it does not by itself teach a model to notice what it doesn't know.
:::
