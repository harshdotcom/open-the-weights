---
title: Your first rented GPU, safely
lead: "Try everything on a free notebook first. Then rent by the hour with a limit, a key, a checkpoint and an alarm, and delete the machine when you leave."
docs: Kaggle, using GPUs | https://www.kaggle.com/docs/efficient-gpu-usage.md; Colab, questions and answers | https://research.google.com/colaboratory/faq.html; Runpod, prices of pods and storage | https://docs.runpod.io/pods/pricing.md
---
::: strip
```fig h=260 alt="A first rental: 20 minutes on set-up, 60 minutes of work, 10 minutes to copy results, then deleted. A forgotten machine keeps running for 48 hours."
t(180, 26, 'one evening, planned', {b:true});
stack(24, 46, 312, 44, [['set up', 20, 'neg'], ['work', 60, 'pos'], ['copy', 10, 'sand']]);
t(180, 116, '1.5 hours x $0.69 = $1.04', {mono:true, size:14});
t(180, 160, 'the same machine, forgotten', {b:true});
box(24, 176, 312, 36, '48 hours', {fill:'hot'}); t(180, 238, '48 hours x $0.69 = $33.12', {mono:true, size:14, c:'hot'});
```
An L4 at Runpod's price of December 2026. The work costs a dollar. Forgetting it for a weekend costs thirty-three.

```fig h=260 alt="A saved checkpoint every hour: when the machine stops at hour 3.5, only half an hour is lost."
t(180, 26, 'save, so that you can lose the machine', {b:true, size:14.5});
line(30, 130, 330, 130, {c:'soft', sw:2}); [0, 1, 2, 3].forEach(h => { const x = 30 + h * 72; dot(x, 130, 7, 'neg'); t(x, 156, h + ' h', {size:13, c:'soft'}); });
cross(282, 130, 9, 'hot'); t(288, 108, 'machine gone', {c:'hot', size:14, a:'middle'}); path('M246 178L282 178', {c:'hot', sw:4}); t(264, 202, 'half an hour lost', {size:14}); t(150, 80, 'checkpoint', {c:'neg', size:14}); arrow([128, 88], [104, 120], {});
t(180, 240, 'everything up to hour 3 is safe', {size:14, c:'soft'});
```
Whoever saves every hour can lose at most one hour. Then even cheap machines that may vanish are good enough.
:::

## Free first

Your first mistakes should cost nothing. Three places give a GPU for free (read on 31 December 2026):

| Place | What you get | Limits |
|---|---|---|
| [Kaggle](https://www.kaggle.com/docs/efficient-gpu-usage.md) | A GPU for 30 hours a week, sometimes more | A session stops after 60 minutes without activity |
| [Google Colab](https://research.google.com/colaboratory/faq.html) | A GPU when one is available, type not promised | At most 12 hours; Google does not publish the other limits |
| [Modal](https://modal.com/pricing) | $30 of computing each month | You write a small Python file in place of a notebook |

Which GPU Kaggle gives has changed in 2026, so look at its menu. Bring your whole experiment here first, with a tiny model and 20 examples. When it runs from start to end without an error, it is ready for a paid machine.

## Before you pay: seven lines on paper

1. **What must fit.** [Weights, cache, working room](@will-it-fit). For training see [Make training fit](@save-memory).
2. **The GPU**, and one that would also do.
3. **The time.** Measure 50 steps in the free notebook, or guess and double it.
4. **The most you will spend.** Set this as a limit or an alarm at the provider. Better: use prepaid credit without automatic top-up.
5. **The disk.** Model file twice (download and result), data, and the programs. 100 GB is a good start for a model of 8B.
6. **Where the results go.** Name the place before you start.
7. **When it is deleted.** Put an alarm in your phone.

```python run
steps, sec_per_step = 1500, 1.1          # measured on 50 steps
price, disk_gb, disk_month = 0.69, 100, 0.10   # an L4 and its disk at Runpod

train = steps * sec_per_step / 3600
hours = train + 0.5                      # set up, download, copy
gpu = hours * price
disk = disk_gb * disk_month * hours / 730
print(f"training {train:.2f} h, rented {hours:.2f} h")
print(f"GPU ${gpu:.2f}, disk ${disk:.2f}, plan for ${2 * (gpu + disk):.2f}")
```

The last number is doubled on purpose. The first rental always takes longer.

## The evening itself

You do not need to open an account while you read. This is how it goes with nearly all providers that rent a machine.

Make a key pair once. The **public** half goes to the provider. The private half never leaves your computer.

```sh plain gpu
$ ssh-keygen -t ed25519
$ cat ~/.ssh/id_ed25519.pub
$ ssh root@<address the provider shows>
```

The name before the `@` is often `root`, but some providers use another one. Their page shows it.

Then, on the machine, look before you work. Is it the GPU you pay for? Is the disk large enough? Start the job inside `tmux`, so that it goes on when your internet connection breaks.

```sh plain gpu
$ nvidia-smi
$ df -h
$ tmux new -s train
$ python train.py 2>&1 | tee train.log
```

`Ctrl+B`, then `D` leaves tmux and lets the job run. `tmux attach -t train` brings you back. At the end, copy the results from your own computer, open them there, and only then delete the machine.

```sh plain gpu
$ rsync -av root@<address>:/workspace/out/ ./out/
$ ls -la out
```

## A checkpoint that really works

A checkpoint is more than the weights. The [optimiser](@optimiser) has its own numbers for each weight, and the program must know at which step it was. Test it before you rent: stop halfway, start again, and compare with a run that never stopped.

```python run type hl=20-22
import torch
import torch.nn.functional as F
from corpus import stories
from minnow import load, tokenizer

tok = tokenizer()
rows = [tok.encode(t).ids[:33] for t in stories(160, seed=5)]
data = torch.tensor(rows).view(20, 8, 33)        # 20 batches of 8 stories

def fresh():
    m = load("checkpoints/step-200")             # Minnow, half trained
    return m, torch.optim.AdamW(m.parameters(), lr=1e-3)

def run(m, opt, start, stop):
    for b in data[start:stop]:
        loss = F.cross_entropy(m(b[:, :-1]).flatten(0, 1), b[:, 1:].flatten())
        opt.zero_grad(); loss.backward(); opt.step()
    return loss.item()

m, opt = fresh(); print(f"never stopped        {run(m, opt, 0, 20):.4f}")
m, opt = fresh(); run(m, opt, 0, 10)
torch.save([m.state_dict(), opt.state_dict(), 10], "ck.pt")

for name, with_opt in (("weights + optimiser", True), ("weights only", False)):
    m, opt = fresh(); weights, moments, step = torch.load("ck.pt")
    m.load_state_dict(weights)
    if with_opt:
        opt.load_state_dict(moments)
    print(f"{name:20} {run(m, opt, step, 20):.4f}")
```

With the optimiser the result is the same as if nothing had happened. Without it, the training goes on, but it is not the same run. In Hugging Face's trainer, the full state is saved every `save_steps`, and `trainer.train(resume_from_checkpoint=True)` goes on from the last one. Write checkpoints to a disk that survives the machine, or copy them away.

::: trap "I stopped it, so it costs nothing"
Stopping a machine frees the GPU, but the disk is still yours, and you pay for it. At Runpod the disk of a stopped machine even costs **double**: $0.20 in place of $0.10 for a GB each month ([its price page](https://docs.runpod.io/pods/pricing.md), copy of 28 October 2026). 200 GB forgotten for a month cost $40. Copy what you need, then **delete**, and look at the bill the next day.
:::

::: note Five habits that keep you safe
- Never put a password, an API key or private data in a notebook that you share.
- Give the machine its own access token, only for reading, and delete the token at the end.
- Open no port to the internet that you do not need. Reach a server on the machine through ssh: `ssh -L 8000:localhost:8000 root@<address>`.
- Do not run commands from a page that you do not understand.
- If the machine shuts itself down, check in the console that the **billing** has stopped too. That is not the same everywhere.
:::

::: exercise What did you forget?
Kabir rented an H100 on Friday at 18:00 for $4.39 an hour. The training ended at 21:00. He closed his laptop. On Sunday at 18:00 he noticed that the machine was still there. What did he pay, and which two lines of the plan would have saved him?
---
48 hours x $4.39 = $210.72. The work itself was 3 hours, or $13.17. The alarm (line 7) would have reminded him, and prepaid credit without top-up (line 4) would have stopped the machine when the money was used. A third way: let the script end with the provider's own command that deletes the machine.
:::

::: quiz Your training must survive a machine that can disappear at any moment. What must a checkpoint hold?
- [ ] The weights
- [ ] The weights and the last loss
- [x] The weights, the state of the optimiser, and the step
---
The run above shows why. For an exact repeat you also save the state of the random numbers and the place in the data.
:::

::: recap
- Make it work for free, then pay.
- Write down the most you will spend, and set that limit at the provider.
- Test your checkpoint by stopping on purpose.
- Copy, check, delete. A stopped machine still costs money.
:::
