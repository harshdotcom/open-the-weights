---
title: Change weights without training
lead: "Open the file, change some numbers, save it. You recolour a shirt with one line, then turn a skill up and down like a volume knob."
docs: Editing Models with Task Arithmetic | https://arxiv.org/abs/2212.04089
---
::: strip
```fig h=250 alt="The rows of the words red and blue in the embedding table are swapped."
const red = [-.21, -.03, 0, -.34, -.29, -.2], blue = [.01, -.56, -.18, -.19, -.28, .01];
t(14, 26, 'before', {a:'start', c:'soft', size:14}); grid(70, 38, [red, blue], {cw:46, ch:30, show:2, size:13, rl:['red', 'blue']});
arrow([150, 106], [222, 150], {c:'hot', sw:2}); arrow([222, 106], [150, 150], {c:'hot', sw:2});
t(14, 146, 'after', {a:'start', c:'soft', size:14}); grid(70, 158, [blue, red], {cw:46, ch:30, show:2, size:13, rl:['red', 'blue']});
t(180, 240, 'the first 6 of 64 numbers in each row', {size:13, c:'soft'});
```
Every word piece has one row of numbers in the first table of Minnow. Swap two rows, and the model mixes up two words. These are the real numbers.

```fig h=250 alt="Tuned weights minus base weights give the change. Base plus a part of the change gives a mixed model."
box(16, 20, 96, 44, 'tuned', {fill:'pos', b:true}); t(130, 47, '\u2212', {size:22}); box(148, 20, 96, 44, 'base', {fill:'neg', b:true}); t(262, 47, '=', {size:22}); box(280, 20, 70, 44, 'skill', {fill:'hot', b:true});
arrow([315, 68], [276, 116], {c:'hot'});
box(16, 120, 96, 44, 'base', {fill:'neg', b:true}); t(130, 148, '+', {size:22}); box(148, 120, 80, 44, 'how much', {size:14}); t(243, 148, '\u00d7', {size:20}); box(258, 120, 70, 44, 'skill', {fill:'hot', b:true});
arrow([180, 170], [180, 198]); t(180, 220, 'a model with that much', {b:true}); t(180, 240, 'of the skill', {b:true});
```
What fine-tuning changed is itself a table of numbers. You can add half of it, or all of it.
:::

## Swap two words

A model file is a set of named tables. `state_dict()` in PyTorch hands them to you, and you may write into them. Here two rows of `embed_tokens` change places. The same table is used [on the way in and on the way out](@whole-model), so one edit changes both what Minnow reads and what it writes.

```python run type hl=8
import torch
from minnow import load, save, say, tokenizer

model, tok = load(), tokenizer()
red, blue = tok.encode(" red").ids[0], tok.encode(" blue").ids[0]
print("before:", say(model, tok, "Asha wears a", 9))
table = model.state_dict()["model.embed_tokens.weight"]
table[[red, blue]] = table[[blue, red]]
print("after: ", say(model, tok, "Asha wears a", 9))

save(model, "minnow-recoloured")
print("saved: ", say(load("minnow-recoloured"), tok, "Ravi wears a", 9))
```

No training, no data, no GPU. The new folder is a complete model that anyone can load. Asha's shirt is now blue, and Ravi's blue shirt is red.

The steps are the same for a real open-weight model. The names of the tables are the ones you see on its page on Hugging Face. Some models have a second table for the way out, called `lm_head`. There, swapping two words means changing both tables.

```python plain gpu
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained("HuggingFaceTB/SmolLM2-135M")
table = model.state_dict()["model.embed_tokens.weight"]
table[some_row] *= 1.1                     # any change you like
model.save_pretrained("my-changed-model")
```

::: trap One edit, many effects
The swap did not only change shirts. Every "red ball" in every story is now a blue one. A row is used wherever its word appears. Before you trust an edit, measure what else moved: in the exercise you will see the story loss go up.
:::

## Turn a skill up and down

By hand you can only do small things, because nobody knows which weights hold "answers questions". But you can **subtract**. Fine-tuned weights minus base weights give a table of all the changes that training made. The paper behind this idea calls it a task vector. Add it to the base in any strength.

```python run
import torch
import torch.nn.functional as F
from corpus import questions, stories
from finetune import score
from make_chat import SEEN
from minnow import load, tokenizer

tok, mixed = tokenizer(), load()
base, chat = load().state_dict(), load("minnow-chat").state_dict()
skill = {name: chat[name] - base[name] for name in base}
texts = [torch.tensor([[0] + tok.encode(s).ids + [0]]) for s in stories(40, 99)]

def story_loss(m):
    with torch.no_grad():
        return sum(F.cross_entropy(m(t[:, :-1])[0], t[0, 1:])
                   for t in texts) / len(texts)

for a in (0, 0.5, 0.75, 1, 1.25, 1.5, 2):
    mixed.load_state_dict({n: base[n] + a * skill[n] for n in base})
    right = score(mixed, tok, questions(SEEN[:15]))
    print(f"{a:4} of the skill: {right:4.0%} right,"
          f" story loss {story_loss(mixed):.2f}")
```

```fig h=340 alt="Right answers rise to 100 percent at full strength and fall to zero at double strength. Story loss rises slowly at first, then steeply." cap="The two columns of numbers above as curves. Between 75% and 100% you get most of the new skill for a small loss of the old one."
const a = [0, .5, .75, 1, 1.25, 1.5, 2], q = [0, 7, 95, 100, 97, 62, 0], l = [.32, .35, .38, .48, .66, 1.15, 3.64];
plot(62, 34, 280, 104, [{p:a.map((v, i) => [v, q[i]]), c:'pos', dots:true}], {y0:0, y1:100, yt:[[0,'0%'],[50,'50%'],[100,'100%']], yl:'right answers'});
plot(62, 180, 280, 104, [{p:a.map((v, i) => [v, l[i]]), c:'neg', dots:true}], {y0:0, y1:4, yt:[[0,'0'],[2,'2'],[4,'4']], xt:[[0,'0'],[.5,'0.5'],[1,'1'],[1.5,'1.5'],[2,'2']], yl:'story loss (low is good)', xl:'how much of the skill is added'});
```

At half strength Minnow still tells stories and hardly answers. At full strength it answers all 60 questions of this test. Beyond that you push the weights to a place where no training ever checked them, and both skills break.

::: widget lora-mix
Move the knob. The same two weight files, mixed in your browser.
:::

::: exercise Measure the damage of the swap
Compute the story loss of Minnow before and after red and blue change places, on 40 stories.
---
```python run
import torch
import torch.nn.functional as F
from corpus import stories
from minnow import load, tokenizer

model, tok = load(), tokenizer()
def story_loss():
    with torch.no_grad():
        ts = [torch.tensor([[0] + tok.encode(s).ids + [0]])
              for s in stories(40, 99)]
        return sum(F.cross_entropy(model(t[:, :-1])[0], t[0, 1:])
                   for t in ts) / len(ts)

print(f"before {story_loss():.3f}")
table = model.state_dict()["model.embed_tokens.weight"]
a, b = tok.encode(" red").ids[0], tok.encode(" blue").ids[0]
table[[a, b]] = table[[b, a]]
print(f"after  {story_loss():.3f}")
```
The loss rises, because the stories themselves still say "red ball" and "blue kite". For those texts the edited model is wrong more often.
:::

::: quiz A tuned copy answers in the right form but has become worse at everything else. What can you try in one minute, without training?
- [ ] Swap two rows of its embedding table
- [x] Mix it with the base, using about 80% of the change
- [ ] Add 200% of the change
---
A mix in between often keeps much of the new skill and more of the old. Test several strengths and keep the best one on your own questions.
:::

::: recap
- A model is a set of named tables. Read them, write them, save them.
- Tuned minus base is the change itself. You can add it in any strength.
- Every edit has side effects. Measure before and after.
:::
