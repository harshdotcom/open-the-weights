---
title: Write LoRA, then use the library
lead: "Under twenty lines are enough to write LoRA yourself. Then you do the same with PEFT, the library that people use for real models."
docs: PEFT quick start | https://raw.githubusercontent.com/huggingface/peft/main/README.md; LoRA settings (PEFT 0.22) | https://raw.githubusercontent.com/huggingface/peft/v0.22.0/docs/source/package_reference/lora.md; LoRA Without Regret, reproduced in TRL | https://raw.githubusercontent.com/huggingface/trl/v1.21.0/docs/source/lora_without_regret.md
---
::: strip
```fig h=260 alt="The input goes two ways: through the frozen table, and through a narrow path A then B. Both results are added."
box(130, 8, 100, 34, 'input x', {fill:'sand', size:14}); box(30, 84, 130, 84, 'W', {fill:'neg', b:true, size:20, sub:'frozen'});
box(236, 78, 84, 30, 'A', {fill:'hot', b:true}); box(236, 144, 84, 30, 'B', {fill:'hot', b:true}); path('M250 110L270 126L250 142M306 110L286 126L306 142', {c:'hot'});
arrow([160, 46], [110, 80]); arrow([204, 46], [268, 74]); ring(180, 210, 14, {c:'soft'}); t(180, 215, '+', {size:18}); arrow([100, 172], [164, 204]); arrow([272, 178], [197, 204]); arrow([180, 226], [180, 254]);
t(334, 131, 'narrow', {size:13, c:'hot'});
```
The old road stays. A narrow second road is built beside it, and only that one is trained.

```fig h=260 alt="Trained numbers: full 217,664, LoRA 18,688. File size: full 874 KB, LoRA 81 KB."
t(12, 28, 'numbers that learn', {a:'start', size:14, c:'soft'}); bars(8, 38, [['full', 217664, 'neg'], ['LoRA', 18688, 'hot']], {w:190, lw:58, rh:34, fmt:v => v.toLocaleString('en-US')});
t(12, 144, 'file to send, in KB', {a:'start', size:14, c:'soft'}); bars(8, 154, [['full', 874, 'neg'], ['LoRA', 81, 'hot']], {w:190, lw:58, rh:34});
```
Minnow with a rank-4 LoRA on every linear layer. For large models the difference is far greater.
:::

## Under twenty lines

A LoRA layer wraps an existing one. It calls the old layer, and adds what comes through the narrow road.

```python run type file=mylora.py
import torch
import torch.nn as nn

class LoRA(nn.Module):
    def __init__(self, layer, r=4, alpha=8):
        super().__init__()
        self.layer = layer.requires_grad_(False)                 # frozen
        self.A = nn.Parameter(torch.randn(r, layer.in_features) / r ** 0.5)
        self.B = nn.Parameter(torch.zeros(layer.out_features, r))
        self.scale = alpha / r

    def forward(self, x):
        return self.layer(x) + (x @ self.A.T @ self.B.T) * self.scale

def wrap(model, r=4, alpha=8):
    model.requires_grad_(False)
    for block in model.model.layers:
        for part in (block.self_attn, block.mlp):
            for name, layer in list(part.named_children()):
                setattr(part, name, LoRA(layer, r, alpha))
    return model
```

`requires_grad_(False)` tells PyTorch to keep no slopes for the old weights, and the optimiser never sees them. Now train with the same rows as in the [last training](@full-tuning).

```python run with=mylora.py
import torch
from corpus import questions
from finetune import ask, chat, score, train
from make_chat import HELD, SEEN, pairs
from minnow import load, tokenizer
from mylora import wrap

torch.manual_seed(0)
tok, model = tokenizer(), wrap(load())
before = load().state_dict()["model.layers.0.mlp.up_proj.weight"]

learn = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"numbers that learn: {learn:,}")
train(model, [chat(tok, q, a) for q, a in pairs(SEEN)], steps=300, lr=1e-3, every=100)

print(ask(model, tok, "What is the work of Asha?"))
print(f"people it trained on: {score(model, tok, questions(SEEN)):.0%},"
      f" ten others: {score(model, tok, questions(HELD)):.0%}")
same = torch.equal(before, model.model.layers[0].mlp.up_proj.layer.weight)
print("the big tables are untouched:", same)
```

Every question it practised is right, with 18,688 learning numbers in place of 217,664. On the ten people it never practised it got 52%, and full training got 28% in its run. Is LoRA better, then? Don't conclude that. The runs had different lengths, and you saw that this score [moves a lot by luck](@data-how-much). The fair reading is: for this job the thin tables lose nothing.

## The same with PEFT

Nobody writes LoRA by hand for a real model. PEFT is Hugging Face's library for it. It finds the layers, adds the thin tables, and saves only them. Because Minnow has the same shape as a Llama model, PEFT works on it as on any other.

```python run hl=10-11
import os, random, torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import LlamaForCausalLM
from finetune import chat, pad
from make_chat import SEEN, pairs
from minnow import tokenizer

torch.manual_seed(0)
model = get_peft_model(LlamaForCausalLM.from_pretrained("minnow-base"),
    LoraConfig(r=4, lora_alpha=8, target_modules="all-linear", task_type="CAUSAL_LM"))
model.print_trainable_parameters()

tok, pick = tokenizer(), random.Random(0)
rows = [chat(tok, q, a) for q, a in pairs(SEEN)]
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
for step in range(300):
    x, y = pad(pick.sample(rows, 16))
    loss = F.cross_entropy(model(input_ids=x).logits.flatten(0, 1), y.flatten())
    opt.zero_grad(); loss.backward(); opt.step()

ids = chat(tok, "What is the work of Zoya?")
out = model.generate(input_ids=torch.tensor([ids]), max_new_tokens=12, do_sample=False)
print(tok.decode(out[0, len(ids):].tolist()))
model.save_pretrained("my-lora")
print("adapter:", os.path.getsize("my-lora/adapter_model.safetensors") // 1000, "KB,",
      "base:", os.path.getsize("minnow-base/model.safetensors") // 1000, "KB")
```

The saved folder is called an **adapter**. It is useless alone: it holds only A and B, and a note that names its base model. Whoever uses it needs exactly that base.

For a real model with the TRL trainer, two arguments are enough:

```python plain gpu
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer

trainer = SFTTrainer(
    model="Qwen/Qwen3-0.6B",
    args=SFTConfig(learning_rate=1e-4),
    train_dataset=dataset,                          # your own rows
    peft_config=LoraConfig(r=16, lora_alpha=32, target_modules="all-linear"),
)
trainer.train()
```

::: note What to put in `target_modules`
If you say nothing, PEFT chooses by the family of the model. For Llama, Mistral and Qwen3 it takes only the query and value layers. Its documentation recommends `"all-linear"`: every linear layer except the output layer. The TRL reproduction of LoRA Without Regret says the same.
:::

::: predict Take PEFT's default, only q_proj and v_proj, with everything else unchanged. How well does Minnow learn?
```python run
import torch
from corpus import questions
from finetune import add_lora, chat, score, train
from make_chat import SEEN, pairs
from minnow import load, tokenizer

torch.manual_seed(0)
tok, model = tokenizer(), add_lora(load(), ("q_proj", "v_proj"), r=4, alpha=8)
print("learn:", sum(p.numel() for p in model.parameters() if p.requires_grad))
train(model, [chat(tok, q, a) for q, a in pairs(SEEN)], steps=300, lr=1e-3)
print(f"people it trained on: {score(model, tok, questions(SEEN)):.0%}")
```
---
Only 20% after the same 300 steps. With 3,584 numbers and no path through the `mlp` tables, it learns far more slowly at this learning rate. More steps or larger ones help: we also tried 900 steps, and it reached 70%. The better cure is to put LoRA on all linear layers from the start.
:::

::: trap The adapter on the wrong base
You train on the Instruct version of a model and load the adapter on its Base version. The shapes fit, no error appears, and the answers are bad. The thin tables were made to correct **one** set of weights. Write the exact name and version of the base beside every adapter.
:::

::: quiz After LoRA training, which file did you change?
- [ ] The weights of the base model
- [x] None of the old ones. A new small file was made
- [ ] The tokenizer
---
The base stays bit for bit the same. That is why you can keep one base and many adapters, and why a failed training costs you only the time and the GPU hours.
:::

::: recap
- A LoRA layer is the old layer plus a narrow path. Only the path learns.
- PEFT does it for real models. Use `target_modules="all-linear"`.
- You save a small adapter. It works only with the base it was trained on.
:::
