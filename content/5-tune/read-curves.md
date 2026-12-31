---
title: What a loss curve is telling you
lead: "Two lines tell you how a training run is going: the loss on the rows it learns from, and the loss on rows it never sees. Learn six shapes, and you know what to change."
docs: TRL, SFT trainer | https://raw.githubusercontent.com/huggingface/trl/v1.21.0/docs/source/sft_trainer.md
---
::: strip
```fig h=250 alt="Good run: training loss and loss on new questions both fall, the new one ends a little higher."
t(180, 22, 'healthy', {b:true});
const X = [0, 25, 50, 75, 100, 125, 150], z = a => a.map((v, i) => [X[i], v]);
plot(48, 50, 290, 140, [{p:z([4.45,.57,.23,.10,.02,.01,0]), c:'pos'}, {p:z([4.44,.62,.49,.41,.27,.25,.26]), c:'neg'}], {y0:0, y1:5, yt:[[0],[2],[4]], xt:[[0],[50],[100],[150]], xl:'steps', yl:'loss'});
t(236, 154, 'new questions', {c:'neg', size:13.5}); t(160, 128, 'practised rows', {c:'pos', size:13.5}); arrow([148, 134], [146, 182], {c:'pos'});
```
Both lines fall and then lie flat. The line of the new questions stays a little higher. That gap is normal.

```fig h=250 alt="Rate too low: both lines fall slowly and are still high at the end."
t(180, 22, 'too slow', {b:true});
const X = [0, 25, 50, 75, 100, 125, 150], z = a => a.map((v, i) => [X[i], v]);
plot(48, 50, 290, 140, [{p:z([4.45,4.28,3.21,2.96,2.34,2.04,1.55]), c:'pos', label:'practised', at:6, ly:20, lx:0}, {p:z([4.44,3.89,3.42,2.97,2.47,2.09,1.79]), c:'neg', label:'new', at:5, ly:-12, lx:14}], {y0:0, y1:5, yt:[[0],[2],[4]], xt:[[0],[50],[100],[150]], xl:'steps', yl:'loss'});
```
Both lines go down together and are still going down when you stop. Nothing is broken. It needs a higher rate, or more steps.

```fig h=250 alt="Too few rows: the training loss is zero at once, and the loss on new questions turns and climbs."
t(180, 22, 'learned by heart', {b:true});
const X = [0, 25, 50, 75, 100, 125, 150], z = a => a.map((v, i) => [X[i], v]);
plot(48, 50, 290, 140, [{p:z([4.84,.11,.01,0,0,0,0]), c:'pos', label:'practised', at:3, ly:-10, lx:30}, {p:z([4.44,1.81,1.74,1.99,2.48,3.15,3.68]), c:'neg', label:'new', at:5, ly:-12}], {y0:0, y1:5, yt:[[0],[2],[4]], xt:[[0],[50],[100],[150]], xl:'steps', yl:'loss'});
```
The lines part. Training looks perfect, and every new question gets worse. This is [overfitting](@overfitting).
:::

## Draw two lines, not one

These are real runs of Minnow, trained on [questions and answers](@full-tuning). The code below measures both losses every 25 steps. The practised rows are about thirty people, the new questions about ten others.

```python run file=curves.py
import torch
import torch.nn.functional as F
from finetune import chat, pad, score, train
from make_chat import HELD, SEEN, pairs
from minnow import load, tokenizer

tok = tokenizer()
rows = [chat(tok, q, a) for q, a in pairs(SEEN)]
new = [chat(tok, q, a) for q, a in pairs(HELD)]

@torch.no_grad()
def loss(m, some):
    x, y = pad(some)
    return F.cross_entropy(m(x).flatten(0, 1), y.flatten()).item()

def curve(name, lr, rows=rows, new=new, size=16):
    m = load()
    a, b = [loss(m, rows)], [loss(m, new)]
    for k in range(6):
        log = train(m, rows, 25, lr, size, seed=k)
        a.append(sum(log[-5:]) / 5)
        b.append(loss(m, new))
    print(name)
    print("  practised", *(f"{v:.2f}" for v in a))
    print("  new      ", *(f"{v:.2f}" for v in b))
    return m

if __name__ == "__main__":
    m = curve("healthy", 5e-4)
    print(f"new, exactly right: {score(m, tok, pairs(HELD)):.0%}")
```

The practised line falls nearly to zero. The new line stops near 0.26. What is left there is what Minnow does not know well: the facts about people whose questions it never practised.

## Five ways to go wrong

The same model, the same function, one thing changed each time.

```python run with=curves.py
from curves import curve, rows

curve("too slow: rate 0.00002", 2e-5)
curve("too fast: rate 0.02", 2e-2)
curve("learned by heart: only 12 rows", 1e-3, rows[:12])
curve("nervous: 1 row in each batch", 1e-3, size=1)
curve("too good: new rows copied from training", 5e-4, new=rows[:120])
```

```fig w=720 h=250 alt="Three more curves: too fast, with the new loss staying near 4; one row per batch, with a restless line; and a leak, where both lines fall to zero."
const X = [0, 25, 50, 75, 100, 125, 150], z = a => a.map((v, i) => [X[i], v]), o = {y0:0, y1:5, yt:[[0],[2],[4]], xt:[[0],[75],[150]], xl:'steps'};
t(135, 24, 'too fast', {b:true}); t(375, 24, 'nervous', {b:true}); t(613, 24, 'too good to be true', {b:true});
plot(38, 46, 190, 140, [{p:z([4.45,1.2,.96,.87,.6,.37,.28]), c:'pos', label:'practised', at:4, ly:-9, lx:30}, {p:z([4.44,3.14,3.68,3.54,3.77,4.22,4.48]), c:'neg', label:'new', at:3, ly:-12}], o);
plot(280, 46, 190, 140, [{p:z([4.45,.67,.66,.54,.47,.51,.65]), c:'pos'}, {p:z([4.44,.85,.79,.82,.72,.91,.9]), c:'neg', label:'new', at:5, ly:-9}], o);
plot(518, 46, 190, 140, [{p:z([4.45,.57,.23,.10,.02,.01,0]), c:'pos'}, {p:z([4.35,.48,.23,.09,.02,.01,0]), c:'neg', label:'both lines at zero', at:6, ly:-14}], o);
```

| Shape | Likely cause | First thing to change |
|---|---|---|
| Both fall, still falling at the end | Rate too low, or too few steps | Rate × 3, or more epochs |
| New loss is high and stays high, or everything jumps | Rate too high | Rate ÷ 3, and [warm-up](@learning-rate) |
| Lines part, new loss climbs | Too few or too similar rows, too many epochs | Stop earlier, add varied rows |
| Restless line that does not settle | Batch too small | More accumulation, or a lower rate |
| New loss as low as training loss | The same rows are in both sets | [Remove the copies](@data-clean) and test again |
| Loss does not move at all, or is `nan` | Nothing is trained, or [all labels are masked](@data-format) | Count the weights that learn, print one row |

The factors of 3 are a rule of thumb: large enough to see a difference, small enough not to jump over the good value.

::: trap A beautiful curve of the wrong thing
In the last run both lines fall to zero, and the model looks perfect. It was tested on rows it had practised. This is the most expensive of the six, because nobody looks for a mistake when the result is good. If a first run is almost perfect, search for the leak before you celebrate.
:::

## Stop at the right moment

In the overfitting run the new loss was lowest at step 50. After that, every step made the model worse. So save a copy at each measurement, and keep the best one. In TRL:

```python plain gpu
from trl import SFTConfig

args = SFTConfig(
    output_dir="out",
    eval_strategy="steps", eval_steps=50,
    save_strategy="steps", save_steps=50,
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    logging_steps=10,
)
```

Give the trainer an `eval_dataset` too, or there is nothing to compare. The two numbers in its log are `loss` and `eval_loss`.

::: idea Loss steers, questions decide
Use the two lines to find a mistake early and to stop in time. Then choose between finished models with [real questions and right answers](@judge-tuning). A lower loss usually means better answers, but not always.
:::

::: hand Is a loss of 0.26 good?
The new questions end at a loss of 0.26 per token. An answer has about 10 tokens, with the end mark. How probable does Minnow find a whole right answer, as a typical value?
---
The loss is the average surprise of one token. For 10 tokens it adds up to 10 × 0.26 = 2.6. The probability that belongs to it is e to the power of −2.6, which is **0.07**.

So a loss that looks tiny can still mean many wrong answers. Most tokens of "Dev has a black crow." are easy. Nearly all of the surprise sits in the one or two tokens that carry the fact, and Minnow is sure of some facts and lost with others. That is how a third of the answers can still be exactly right.
:::

::: quiz After epoch 1 the two losses are 0.9 and 1.0. After epoch 3 they are 0.2 and 1.4. What do you do?
- [ ] Train three more epochs, because the training loss still falls
- [x] Use the copy from epoch 1, and look for more varied rows
- [ ] Raise the learning rate
---
The new loss rose from 1.0 to 1.4 while the training loss fell. The model is learning the rows by heart. The best copy is the one with the lowest loss on new rows.
:::

::: recap
- Always draw two lines: rows it practises, and rows it never sees.
- Falling together is learning. Parting is learning by heart. Both at zero is a leak.
- Save often, keep the copy with the lowest loss on new rows.
- The curve finds mistakes. Real questions choose the model.
:::
