---
title: Six shapes of training data
lead: "What data do you need to fine-tune a model? It depends on the method. Each one eats rows of a fixed shape, and you can see all six here."
docs: Dataset formats (TRL 1.21) | https://raw.githubusercontent.com/huggingface/trl/v1.21.0/docs/source/dataset_formats.md; SFT trainer (TRL 1.21) | https://raw.githubusercontent.com/huggingface/trl/v1.21.0/docs/source/sft_trainer.md
---
::: strip
```fig h=330 alt="Six rows of data as bars. Warm parts are learned, sand parts are only read. In a preference row one answer is pushed up and one down."
const row = (y, name, parts) => { t(12, y, name, {a:'start', size:14, b:true}); let x = 12; for (const [w, c, l] of parts) { box(x, y + 7, w, 24, l, {fill:c, size:13, r:4, c: c === 'card' ? 'line' : 'n'}); x += w + 4; } };
row(18, 'plain text', [[336, 'pos', 'every word is learned']]);
row(70, 'question and answer', [[130, 'sand', 'question'], [202, 'pos', 'answer']]);
row(122, 'conversation', [[60, 'sand', 'user'], [92, 'pos', 'model'], [50, 'sand', 'user'], [122, 'pos', 'model']]);
row(174, 'preference pair', [[100, 'sand', 'question'], [114, 'pos', 'better: more'], [114, 'neg', 'worse: less']]);
row(226, 'question and checker', [[130, 'sand', 'question'], [202, 'card', 'a program gives points']]);
row(278, 'tool calls', [[60, 'sand', 'user'], [92, 'pos', 'call a tool'], [70, 'sand', 'result'], [102, 'pos', 'answer']]);
```
One row of each kind. The sand parts are only read. The warm parts are what the model learns to write, and the pale green one is what it learns to avoid.

```fig h=330 alt="Which method takes which shape: SFT takes text, answers, conversations and tool calls; DPO takes pairs; GRPO takes questions with a checker."
const L = ['plain text', 'question, answer', 'conversation', 'tool calls', 'preference pair', 'question, checker'].map((s, i) => box(8, 14 + i * 52, 150, 36, s, {fill:'sand', size:14}));
const R1 = box(246, 80, 106, 70, 'SFT', {fill:'pos', b:true, sub:'copy this'}), R2 = box(246, 210, 106, 52, 'DPO', {fill:'hot', b:true, sub:'prefer this'}), R3 = box(246, 272, 106, 52, 'GRPO', {fill:'neg', b:true, sub:'earn points'});
for (let i = 0; i < 4; i++) arrow([162, L[i].r[1]], [242, 92 + i * 15]); arrow([162, L[4].r[1]], [242, 236]); arrow([162, L[5].r[1]], [242, 298]);
```
Three methods, three kinds of food. SFT copies good answers. DPO learns [from pairs](@preference) and GRPO [from points](@rewards), and both have a lesson later. Most projects need only the first.
:::

## One real row of each

A training set is a list of rows, usually one JSON object on each line of a file (`.jsonl`). The rows below use the names that TRL expects. TRL is Hugging Face's library for training language models after pretraining. The longer rows are broken into several lines here only to fit the page. In the file each row stays on one line.

**1. Plain text.** For [continued pretraining](@new-knowledge): a new language, a new field, a lot of pages.

```json
{"text": "Zoya is a doctor. She helps sick people every day."}
```

**2. Question and answer.** The model reads the prompt and learns the completion. This is the shape to begin with.

```json
{"prompt": [{"role": "user", "content": "What is the work of Zoya?"}],
 "completion": [{"role": "assistant", "content": "Zoya is a doctor."}]}
```

**3. Conversation.** Several turns, maybe with a `system` message at the top that sets the rules. For chatbots that must follow a longer talk. The next lesson shows the setting that makes only the model's turns teach.

```json
{"messages": [{"role": "user", "content": "What is the work of Zoya?"},
              {"role": "assistant", "content": "Zoya is a doctor."},
              {"role": "user", "content": "And which animal?"},
              {"role": "assistant", "content": "She has a white horse."}]}
```

**4. Preference pair.** Two answers to one question, and you say which is better. For taste, tone and length, where "right" is hard to define but easy to see.

```json
{"prompt": [{"role": "user", "content": "What is the work of Zoya?"}],
 "chosen": [{"role": "assistant", "content": "Zoya is a doctor."}],
 "rejected": [{"role": "assistant", "content": "Well, that depends."}]}
```

**5. Question with a checker.** No answer to copy. The model tries several times, and a program you write gives points. The extra field is for your program.

```json
{"prompt": [{"role": "user", "content": "What is 17 x 6?"}], "solution": "102"}
```

**6. Tool calls.** The model learns when to call a function and with which values. The list of available functions goes into a second field, `tools`.

```json
{"messages": [
   {"role": "user", "content": "Turn on the living room lights."},
   {"role": "assistant", "tool_calls": [{"type": "function", "function":
      {"name": "control_light",
       "arguments": {"room": "living room", "state": "on"}}}]},
   {"role": "tool", "name": "control_light", "content": "The lights are on."},
   {"role": "assistant", "content": "Done!"}],
 "tools": [{"type": "function", "function": {"name": "control_light"}}]}
```

The real `tools` entry also describes each argument; it is cut short here.

## Know your rows before you train

The names of the fields decide what a trainer does with a row. A small function that names the shape finds most mistakes in a file before a GPU costs you money.

```python run file=shapes.py
def shape(row):
    keys = set(row)
    if {"chosen", "rejected"} <= keys:
        return "preference pair -> DPO"
    if "tools" in keys:
        return "tool calls -> SFT"
    if "messages" in keys:
        return "conversation -> SFT"
    if {"prompt", "completion"} <= keys:
        return "question and answer -> SFT"
    if "prompt" in keys:
        return "question only -> GRPO, with a checker"
    if "text" in keys:
        return "plain text -> SFT, every word is learned"
    return "NOT READY, fields: " + ", ".join(sorted(keys))


if __name__ == "__main__":
    print(shape({"prompt": "The sky is", "completion": " blue."}))
    print(shape({"prompt": "Hi", "chosen": "Hello!", "rejected": "What?"}))
```

::: predict A colleague gives you two files. What does the function say?
```python run with=shapes.py
from shapes import shape

print(shape({"question": "Who is the doctor?", "answer": "Zoya."}))
print(shape({"text": "Q: Who is the doctor? A: Zoya."}))
```
---
The first row has good content under the wrong names, so nothing can train on it yet. Rename the fields.

The second one runs, and that is the danger. As plain text, the model learns to write the **question** too, not only the answer. The next lesson shows how to train on the answer alone.
:::

::: note Which shape first
Start with question and answer. If the job is a talk, use conversations. Add preference pairs later, when the answers are right but you want them better. Use a checker when a program can tell right from wrong, as in sums, code or a fixed format.
:::

::: exercise Write one row for your own job
Think of a real task and write one question-and-answer row for it. Then ask: would a new colleague, who sees only the prompt, be able to write that answer?
---
If not, the row is not fair. The answer uses something that isn't in the prompt, such as an order number or a rule of your office. A model trained on such rows learns to **invent** what is missing. Put the missing facts into the prompt, as you will do later when the model is in use.
:::

::: quiz You have 3,000 old support letters with the answers your best people wrote. Which method can you use at once?
- [x] SFT, with the letter as prompt and the answer as completion
- [ ] DPO, because the answers are good
- [ ] GRPO, because there are many of them
---
DPO needs two answers to each question, one better and one worse. GRPO needs a program that scores answers. You have good examples to copy, and copying is what SFT does.
:::

::: recap
- The method decides the shape of a row, and the field names tell the trainer which parts to learn.
- SFT copies answers, DPO learns from pairs, GRPO learns from points.
- Everything a good answer needs must stand in the prompt.
:::
