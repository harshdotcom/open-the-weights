---
title: The template and the mask
lead: "Before training, a conversation becomes one line of tokens with markers in it, and the question is covered so that only the answer teaches."
docs: Chat templates (transformers) | https://raw.githubusercontent.com/huggingface/transformers/main/docs/source/en/chat_templating.md; SFT trainer (TRL 1.21) | https://raw.githubusercontent.com/huggingface/trl/v1.21.0/docs/source/sft_trainer.md; Chat templates in TRL | https://raw.githubusercontent.com/huggingface/trl/v1.21.0/docs/source/chat_templates.md
---
::: strip
```fig h=250 alt="A question and an answer become one row of text with markers for user, model and end."
box(14, 16, 190, 36, 'What is Zoya?', {fill:'sand'}); box(156, 66, 190, 36, 'Zoya is a doctor.', {fill:'pos'});
arrow([180, 110], [180, 138]);
const p = tokens(8, 150, ['<|user|>', 'What is Zoya?'], {size:13.5, hl:[0]}); const q = tokens(8, 188, ['<|model|>', 'Zoya is a doctor.', '<|end|>'], {size:13.5, hl:[0, 2]});
t(180, 238, 'three special tokens mark who speaks', {size:14, c:'soft'});
```
To the model there is no "chat". There is one line of tokens, and markers that say who speaks.

```fig h=250 alt="Labels under each token: minus 100 for the question, the token itself for the answer."
const a = ['user', 'What', 'is', 'Zoya', '?', 'model'], b = ['Zoya', 'is', 'a', 'doctor', '.', 'end'];
a.forEach((s, i) => { box(8 + i * 58, 40, 54, 32, s, {fill:'card', size:13.5}); t(35 + i * 58, 94, '\u2212100', {mono:true, size:13.5, c:'soft'}); });
b.forEach((s, i) => { box(8 + i * 58, 146, 54, 32, s, {fill:'pos', size:13.5}); t(35 + i * 58, 200, s, {mono:true, size:13, c:'pos'}); });
t(8, 26, 'read, but no lesson from it', {a:'start', size:14, c:'soft'}); t(8, 132, 'read, and learned', {a:'start', size:14, c:'pos'}); t(180, 234, 'below each token: its label', {size:14, c:'soft'});
```
The label −100 means "do not count a mistake here". The model learns only from the answer and from the end marker.
:::

## See it with real tokens

A **chat template** is the rule that turns a conversation into one row of tokens. Minnow's template is the short function `chat()` in the lab. It returns the tokens and, beside them, the **labels**: what the model should have written at each place.

```python run
from finetune import chat
from minnow import tokenizer

tok = tokenizer()
ids, labels = chat(tok, "What is the work of Zoya?", "Zoya is a doctor.")
print(f"{'token':12}{'id':>5}{'label':>7}")
for i, label in zip(ids, labels):
    print(f"{tok.decode([i], skip_special_tokens=False):12}{i:5}{label:7}")
```

Each token is guessed from the tokens before it, so the training loop compares the label with the guess made one place earlier. The model still reads the question, and attention uses it. Only the [loss](@loss) skips it: PyTorch's `cross_entropy` ignores every place with the label -100. This is called **masking**.

Why cover the question? You want the model to learn to answer, not to write questions like your customers. And if the questions are long and the answers short, most of the lesson would be about the questions.

The last token matters as much as the words. `<|end|>` is part of what is learned. A model that never saw an end marker in training does not know when to stop.

## Every model has its own markers

Makers choose their own markers. Mistral-7B-Instruct puts the user's words between `[INST]` and `[/INST]`. Zephyr-7B grew from the same base model and uses `<|user|>` and `<|assistant|>`. You don't have to remember any of this. The template is stored with the tokenizer, and one call applies it. Here is that call, with Minnow's tokenizer and a short template:

```python run hl=10
from transformers import PreTrainedTokenizerFast

tok = PreTrainedTokenizerFast(tokenizer_file="tokenizer.json")
tok.chat_template = (
    "{% for m in messages %}<|{{ m.role }}|>{{ m.content }}"
    "{% if m.role == 'model' %}<|end|>{% endif %}{% endfor %}"
    "{% if add_generation_prompt %}<|model|>{% endif %}")

talk = [{"role": "user", "content": "What is the work of Zoya?"}]
ids = tok.apply_chat_template(talk, add_generation_prompt=True)["input_ids"]
print(tok.decode(ids))
print(ids)
```

`add_generation_prompt=True` adds the marker that opens the model's turn. Without it, a model may go on writing the user's message.

::: predict minnow-chat knows all 30 people it was trained on. How many questions does it answer if you write "User:" and "Assistant:" in place of the markers?
```python run
from corpus import questions
from make_chat import SEEN
from minnow import load, tokenizer

m, tok = load("minnow-chat"), tokenizer()

def right(before, after):
    good = 0
    for q, answer in questions(SEEN):
        ids = tok.encode(before + q + after).ids
        good += tok.decode(m.write(ids, 24)[len(ids):]).strip() == answer
    return good / len(questions(SEEN))

print(f"right markers:        {right('<|user|>', '<|model|>'):.0%}")
print(f"User: ... Assistant:  {right('User: ', ' Assistant:'):.0%}")
print(f"no markers at all:    {right('', ''):.0%}")
```
---
Same weights, same questions, and it falls from every answer right to almost none. "User:" is text this model never met.

The last line is a surprise: with no markers it still answers everything. The likely reason: Minnow has seen so few kinds of text that a question alone is enough of a sign. Don't count on that with a larger model. The transformers documentation warns that wrong control tokens make a model drastically worse.
:::

::: trap Two templates, one model
You train with your own "### Question:" text, then serve the model with a program that uses the template from its tokenizer. Both sides run without an error, and the answers are poor. Use the template of the model for training **and** for serving. If you make a string first and turn it into tokens later, set `add_special_tokens=False`, or the start marker appears twice.
:::

## What to set in TRL

TRL masks the question by itself if your rows have `prompt` and `completion`. With `messages` it learns from everything, the user's words too, unless you ask otherwise:

```python plain
from trl import SFTConfig

config = SFTConfig(assistant_only_loss=True)
```

For this, the template must mark the model's turns with `{% generation %}`. For well-known families such as Qwen3, TRL adds the marks for you.

::: exercise Mask a talk with two turns
Write the labels for a conversation: user, model, user, model. Both answers must teach, both questions must be covered.
---
```python run
from minnow import tokenizer

tok = tokenizer()
END, USER, MODEL = 0, 1, 2

def talk(turns):
    ids, labels = [], []
    for who, text in turns:
        words = tok.encode(text).ids
        if who == "user":
            row = [USER] + words + [MODEL]
            ids, labels = ids + row, labels + [-100] * len(row)
        else:
            row = words + [END]
            ids, labels = ids + row, labels + row
    return ids, labels

ids, labels = talk([("user", "What is Zoya?"), ("model", "Zoya is a doctor."),
                    ("user", "And Dev?"), ("model", "Dev is a builder.")])
print(tok.decode([i for i, l in zip(ids, labels) if l != -100],
                 skip_special_tokens=False))
print(len(ids), "tokens,", sum(l != -100 for l in labels), "of them teach")
```
Print the learned part of a few rows before every real training run. It takes a minute, and it finds a wrong mask at once.
:::

::: quiz Your tuned model answers well, and then goes on and invents the next question of the user. What is the most likely cause?
- [ ] The learning rate was too low
- [x] The end marker was missing in the training rows, or was masked
- [ ] The answers were too short
---
A model stops when it writes the end marker. If no row taught it to, it does what it always does: it continues the text, and after an answer comes a question.
:::

::: recap
- A chat template turns a talk into one row of tokens. Use the model's own, for training and for serving.
- Label -100 covers the question. The answer and the end marker teach.
- Look at one finished row, token by token, before you train.
:::
