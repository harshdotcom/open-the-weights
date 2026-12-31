---
title: The life of a model, stage by stage
lead: "Between random numbers and the assistant on your phone lie five or six kinds of training. Know the stages, and you can read most model names and choose where to begin."
docs: OLMo 3, every stage published | https://arxiv.org/html/2512.13961; Tulu 3, an open recipe after pretraining | https://arxiv.org/abs/2411.15124
---
::: strip
```fig h=250 alt="The same question to two models: the base model goes on with a story, the chat model answers."
t(180, 28, 'What is the work of Zoya?', {b:true, c:'sand', size:16});
box(14, 48, 332, 72, 'a long rope near the market.\nShe gave the long rope to ...', {fill:'card', size:15}); t(180, 141, 'base model: goes on with a story', {c:'soft', size:14});
box(14, 164, 332, 48, 'Zoya is a doctor.', {fill:'pos', size:16}); t(180, 234, 'after instruction training: answers', {c:'soft', size:14});
```
One village, one set of facts, the same number of weights. Only the last, short stage of training differs.
:::

## Same weights, new habits

The largest stage comes first. **Pretraining** gives the model its knowledge of language and the world, and it takes nearly all of the GPU-hours. The result is a **base model**. It continues text, and that is all it does.

```python run
from minnow import load, tokenizer
from finetune import ask

tok = tokenizer()
for name in ["minnow-base", "minnow-chat"]:
    print(name)
    for question in ["What is the work of Zoya?", "Which animal does Kabir have?"]:
        print("   ", question, "->", repr(ask(load(name), tok, question, 14)))
```

Both models have the same 217,664 weights in the same places. The base model read about the horse and the parrot hundreds of times, and it still does not **answer**, because no story in Neelpur is a question. The chat model saw a few hundred questions with answers. It did not learn new facts there. It learned a habit: after a question comes a short answer.

Researchers at Meta saw the same at full size. In the [LIMA study](https://arxiv.org/abs/2305.11206), 1,000 careful examples were enough to turn a base model of 65 billion weights into a good assistant. They concluded that nearly all knowledge comes from pretraining.

## The stages and what they need

```fig w=720 h=250 alt="The stages of a model from random numbers to a small file: pretraining, instructions, preferences, rewards, then smaller copies."
const S = [['random', 'numbers', 'card', 'Minnow step 0'], ['base', 'continues text', 'neg', 'name: -Base'], ['instruct', 'answers', 'sand', 'name: -Instruct, -it'], ['preferred', 'answers well', 'sand', 'often the same name'], ['thinking', 'reasons first', 'pos', 'name: -Thinking']];
S.forEach(([a, b, c, d], i) => { box(12 + i * 142, 72, 122, 64, a, {fill:c, sub:b, b:true, size:15.5}); t(73 + i * 142, 156, d, {size:13, c:'soft'}); if (i) arrow([136 + (i - 1) * 142, 104], [153 + (i - 1) * 142, 104], {c:'soft', head:7}); });
['trillions\nof tokens', 'thousands to millions\nof examples', 'pairs:\nbetter, worse', 'tasks with\na checker'].forEach((s, i) => t(144 + i * 142, 34, s, {size:13.5, c:'soft'}));
arrow([642, 172], [500, 206], {bend:-.2, c:'soft'}); box(330, 188, 168, 42, 'fewer bits, or a pupil', {fill:'hot', size:14.5}); t(318, 214, 'to run it cheaply', {a:'end', size:14, c:'soft'});
```

Above the arrows stands what is fed in, in the boxes what the model can do then. Below them you see what to look for in the name.

| Stage | It learns from | What changes | More in |
|---|---|---|---|
| Pretraining | trillions of tokens of text | knowledge, languages, code | [this part](@training-data) |
| Mid-training | about 100 billion better tokens | maths, code, long texts | OLMo 3 and SmolLM3 describe it |
| Instruction tuning (SFT) | questions with good answers | it answers, in a style | [part 5](@full-tuning) |
| Preferences (DPO, RLHF) | pairs: this answer is better | tone, care, usefulness | [DPO](@preference) |
| Rewards (RL) | tasks that a program can check | it reasons before it answers | [rewards](@rewards) |
| Your fine-tuning | your examples | your format, your task | [LoRA](@lora-idea) |
| Distilling | answers of a larger model | a small model copies a large one | [distilling](@distil) |
| Quantising | nothing, or a small sample of text to set the scales | the same weights in fewer bits | [fewer bits](@fewer-bits) |

Not every model goes through all of them, and the order can vary. OLMo 3 read 5.5 trillion tokens in pretraining, then 100 billion in mid-training and 100 billion of long texts. Everything after that is small beside it. The **skills you notice** in a chat come mostly from the small stages. The **knowledge** comes from the big one.

::: idea Begin at the last stage that suits you
To chat or build a product: take the instruct model. To teach your own strict format from many examples: try the base model and the instruct model, and keep the better one. To save memory: take a quantised file of the finished model. Never begin at the start.
:::

::: predict Give the chat model the beginning of a story, without any question. Has it forgotten how to tell one?
```python run
from minnow import load, tokenizer, say

tok = tokenizer()
print(say(load("minnow-chat"), tok, "One morning, Asha", 32))
```
---
It can still do it, because we mixed stories into its fine-tuning on purpose. Its loss on stories did get worse, from 0.316 to 0.467. Every later stage pushes a little on what was there before. When it pushes too hard, the model [forgets](@forgetting).
:::

::: trap Using a base model as a chat model
You download `Qwen3.5-9B-Base`, ask it a question, and it may answer with three more questions. It is not broken. It continues a text that looks to it like a list of questions. For questions and answers take the version without `-Base`. Names differ between makers: Google marks the other one, so `gemma-4-12B` is the base model and `gemma-4-12B-it` is the one that answers.
:::

::: exercise Read the names
What can you say about each of these files: `Qwen3.5-9B-Base`, `gemma-4-12B-it`, `Param2-17B-A2.4B-Thinking`, and a file that ends in `Q4_K_M.gguf`?
---
The first is a base model with 9 billion weights, made to be tuned further. The second follows instructions ("it"). The third has 17 billion weights, of which 2.4 billion work on each token, and reasons before it answers. The last is a finished model after the last stage: stored with 4 bits for most weights (nearly 5 on average), for programs of the llama.cpp family.
:::

::: quiz A shop wants a model that answers questions about its opening hours in a friendly tone. Which stage should it pay for?
- [ ] Pretraining, so that the model knows the shop
- [ ] Rewards with a checker, so that it reasons
- [x] None at first: an instruct model with the opening hours in the prompt
---
Facts that change belong in the prompt. An instruct model is friendly already. Fine-tuning comes later, if a test shows that the tone or the format is not good enough. [Do you need to tune at all?](@need-tuning) starts part 5.
:::

::: recap
- Pretraining gives knowledge, and costs nearly everything.
- Later stages give habits: to answer, to be useful, to reason.
- `-Base` continues text, `-Instruct` or `-it` answers, `-Thinking` reasons first.
- Quantising and distilling make a finished model cheaper to run.
- Start as late in this chain as you can.
:::
