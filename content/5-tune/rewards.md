---
title: Learn from a mark, not an answer
lead: "Let the model try eight times, give each try a mark, and make the better tries more probable. That is reinforcement learning, and it is how reasoning models are made. You run it on Minnow."
docs: TRL, GRPO trainer | https://raw.githubusercontent.com/huggingface/trl/v1.21.0/docs/source/grpo_trainer.md; DeepSeekMath (GRPO) | https://arxiv.org/abs/2402.03300; DeepSeek-R1 | https://arxiv.org/abs/2501.12948
---
::: strip
```fig h=270 alt="Eight tries at one question. Two are right and get a mark of one, six are wrong and get zero. The two are pushed up, the others down."
t(180, 24, 'Which animal does Dev have?', {b:true});
const A = ['Diya has a brown dog.', 'Diya has a brown dog.', 'Diya has a brown dog.', 'llow.', 'Diya has a brown dog.', 'Dev has a black crow.', 'Dev has a black crow.', 'Diya has a brown dog.'];
A.forEach((s, i) => { const ok = s === 'Dev has a black crow.', y = 40 + i * 26; box(16, y, 200, 21, s, {fill: ok ? 'pos' : 'card', size:13, r:4}); t(238, y + 15, ok ? '1' : '0', {mono:true, size:15}); if (ok) arrow([270, y + 19], [270, y + 2], {c:'pos', sw:3}); else arrow([270, y + 2], [270, y + 19], {c:'neg'}); });
t(318, 130, 'mean\n0.25', {size:14, c:'soft'});
```
Eight real tries of Minnow at one question. Tries above the mean are pushed up, tries below it are pushed down.

```fig h=270 alt="Right answers on the practised questions rise from 35 percent to 75 percent after thirty steps of reinforcement learning."
t(180, 24, 'nobody showed it an answer', {b:true});
bars(8, 56, [['before', 35, 'neg'], ['after 30 steps', 75, 'hot']], {w:160, lw:118, rh:62, size:15, fmt:v => v + '%'});
t(180, 214, 'questions where it practised,\nwith only "right" or "wrong" to learn from', {size:13.5, c:'soft'});
```
A mark was enough. The right answer was somewhere inside Minnow already, among its tries.
:::

## When checking is easier than writing

For a sum, a program or a form, you may not have a perfect worked answer for every question. But a few lines of code can **check** one: does the number match, do the tests pass, is the JSON valid?

This is what reinforcement learning (RL) needs. The model tries, a checker gives a mark (the **reward**), and training raises the probability of tries with a good mark. No row says what the model should have written.

First look at the tries. `minnow-chat` was never trained on questions about Dev. Its best guess is often wrong, but it does not always make the same guess.

```python run file=tries.py
import torch
from finetune import END, chat
from minnow import load, tokenizer

tok = tokenizer()

@torch.no_grad()
def tries(m, question, n=8, length=14):
    """n answers to one question, each drawn by chance."""
    ids = new = torch.tensor([chat(tok, question)] * n)
    start, cache = ids.shape[1], m.empty_cache()
    for _ in range(length):
        new = torch.multinomial(m(new, cache)[:, -1].softmax(-1), 1)
        new[(ids[:, start:] == END).any(1)] = END      # this one is finished
        ids = torch.cat([ids, new], 1)
    return ids, start

def text(row):
    row = row.tolist()
    return tok.decode(row[:row.index(END)] if END in row else row).strip()

if __name__ == "__main__":
    torch.manual_seed(0)
    ids, start = tries(load("minnow-chat"), "Which animal does Dev have?")
    for row in ids:
        print(text(row[start:]))
```

Two of the eight are right. That is all RL needs: something to push up. If **no** try is ever right, every mark is 0 and nothing can be learned.

## Compare inside the group

A mark of 1 says little by itself. For an easy question it is normal, for a hard one it is a great result. So each try is compared with the other tries at the **same** question: mark minus the mean of the group, divided by the spread. This is the G in **GRPO**, group relative policy optimization.

::: hand Eight tries, two right
The marks are 0, 1, 0, 0, 1, 0, 0, 0. The spread (standard deviation) is 0.46. What is the push for a right try, and what for a wrong one?
---
The mean is 2 / 8 = 0.25. A right try gets (1 − 0.25) / 0.46 = **+1.6**. A wrong one gets (0 − 0.25) / 0.46 = **−0.5**.

Six pushes of −0.5 and two of +1.6 add up to about zero. Probability is moved from the bad tries to the good ones. And if all eight are right, or all wrong, every push is 0 and this question teaches nothing.
:::

```python run file=grpo.py with=tries.py hl=18-19,23
import random
import torch
from corpus import questions
from finetune import END, score
from make_chat import HELD
from minnow import load
from tries import text, tok, tries

def train_rl(m, qs, reward, steps=30, lr=3e-4):
    torch.manual_seed(0)
    r, opt = random.Random(0), torch.optim.AdamW(m.parameters(), lr=lr)
    marks = []
    for s in range(steps):
        total = 0
        for q, a in r.sample(qs, 6):
            ids, start = tries(m, q)
            new = ids[:, start:]
            mark = torch.tensor([float(reward(text(x), a)) for x in new])
            push = (mark - mark.mean()) / (mark.std() + 1e-4)
            logp = m(ids[:, :-1]).log_softmax(-1)[:, start - 1:]
            logp = logp.gather(-1, new[..., None])[..., 0]
            real = torch.cat([new[:, :1] * 0 + 1, new[:, :-1] != END], 1)
            total -= (push * (logp * real).sum(1) / real.sum(1)).mean()
            marks.append(mark.mean().item())
        opt.zero_grad(); (total / 6).backward(); opt.step()
        if s % 10 == 9:
            print(f"step {s + 1}: mean mark {sum(marks[-60:]) / 60:.2f}")

if __name__ == "__main__":
    practice, others = questions(HELD[:5]), questions(HELD[5:])
    m = load("minnow-chat")
    def show():
        print(f"right: practised people {score(m, tok, practice):.0%},"
              f" others {score(m, tok, others):.0%}")
    show()
    train_rl(m, practice, reward=lambda answer, right: answer == right)
    show()
```

From 35% to 75%, and Minnow was never shown a single right answer. It was only told which of its own tries were good. The other five people were not practised. Their result fell from 65% to 50%, which is 3 of 20 questions. That can be chance, but do watch it: RL can [forget](@forgetting) too.

Full GRPO adds two safety belts to this loop: it limits how far one step may move a probability, and it can hold the model near a frozen copy. The idea is the same.

## Reasoning models

Take a large model, questions with checkable answers, and let it write a long text before the final answer. Only the final answer is checked, not the steps before it. DeepSeek reported for R1 that reasoning can grow out of this pure RL, with no human-written chains of thought. Longer, more careful texts led to more right answers, so they were pushed up. You will meet the result, and its price, in [Models that think first](@thinking-models).

```python plain gpu
from trl import GRPOConfig, GRPOTrainer

def right_number(completions, answer, **kwargs):     # your checker
    return [float(c.strip().endswith(a))
            for c, a in zip(completions, answer)]

trainer = GRPOTrainer(
    model="my-sft-model",
    reward_funcs=right_number,
    args=GRPOConfig(output_dir="rl", num_generations=8,
                    max_completion_length=512, learning_rate=1e-5),
    train_dataset=sums,                # columns: prompt, answer
    peft_config=lora,                  # a LoraConfig, as before
)
trainer.train()
```

Any other column of your data, here `answer`, is handed to the reward function by name. With plain-text prompts, `completions` is a list of strings. RL is expensive, because the model must write all those tries. TRL says that its own maths example takes about a day on 8 GPUs (read on 31 December 2026).

::: trap The model learns your checker, not your wish
It will find the cheapest way to a good mark. This is called **reward hacking**. If tests give the mark, it may learn to special-case the tests. If a judge likes long answers, answers get long. Read real outputs every day of an RL run, not only the curve.
:::

::: exercise Hack your own reward
You want shorter answers. So the mark of every answer is minus its number of characters. Run it for 40 steps and look at what Dev and Asha get.
---
```python run with=tries.py,grpo.py
from corpus import questions
from finetune import ask
from grpo import train_rl
from make_chat import SEEN
from minnow import load
from tries import tok

m = load("minnow-chat")
train_rl(m, questions(SEEN), lambda answer, right: -len(answer), steps=40)
for q, _ in questions(["Dev", "Asha"])[::3]:
    print(q, "->", repr(ask(m, tok, q)))
```
The shortest answer has no characters at all. The reward went up all the time and the model is now useless. Nothing is broken: it did what the reward said. A better reward gives a mark only if the answer is **right**, and takes off a little for length.
:::

::: quiz You train with RL on 500 hard puzzles. After an hour the mean mark is still exactly 0. What is the best next step?
- [ ] Raise the learning rate ten times
- [x] Begin with easier puzzles, or tune on worked examples first
- [ ] Use 4 tries per question to save time
---
With all marks at 0 every push is 0, at any rate. The model must sometimes succeed before RL can help. Easier questions or some worked examples get it there. Fewer tries make a lucky hit even rarer.
:::

::: recap
- RL needs a checker, not model answers. The checker's mark is the reward.
- Each try is compared with the other tries at the same question.
- It can only strengthen what the model sometimes does already.
- The model optimises exactly what you measure. Read its outputs.
:::
