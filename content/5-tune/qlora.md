---
title: Tune a large model on one card
lead: "QLoRA stores the frozen weights in 4 bits and trains a LoRA on top. That is how a model of 65 billion weights was tuned on a single GPU."
docs: QLoRA: Efficient Finetuning of Quantized LLMs | https://arxiv.org/abs/2305.14314; Quantization (PEFT 0.22) | https://raw.githubusercontent.com/huggingface/peft/v0.22.0/docs/source/developer_guides/quantization.md; bitsandbytes in transformers | https://raw.githubusercontent.com/huggingface/transformers/main/docs/source/en/quantization/bitsandbytes.md
---
::: strip
```fig h=270 alt="Memory to tune Qwen3-8B: full training in BF16 66 GB, LoRA about 17 GB, QLoRA about 7 GB, before activations."
t(12, 30, 'to tune Qwen3-8B, in GB', {a:'start', size:14, c:'soft'});
bars(8, 46, [['full', 65.5, 'neg'], ['LoRA', 17.1, 'neg'], ['QLoRA', 6.8, 'hot']], {w:240, lw:72, rh:48, fmt:v => v === 17.1 ? '' : v.toFixed(0), size:13.5}); t(111, 123, '17', {c:'on', size:13.5});
line(80 + 240 * 24 / 65.5, 46, 80 + 240 * 24 / 65.5, 196, {c:'pos', dash:true}); t(80 + 240 * 24 / 65.5, 216, 'a card with 24 GB', {c:'pos', size:14}); t(180, 252, 'activations come on top', {size:14, c:'soft'});
```
What must lie on the GPU before the first row is read. With LoRA the frozen weights are nearly all of it, so that is where to save.

```fig h=270 alt="The sixteen levels of NF4 stand close together near zero, where most weights of Minnow are, and far apart at the edges."
const L = [-1, -.696, -.525, -.395, -.284, -.185, -.091, 0, .08, .161, .246, .338, .441, .563, .723, 1], H = [158, 112, 151, 203, 280, 343, 509, 597, 699, 813, 886, 938, 923, 810, 784, 732, 613, 496, 377, 267, 216, 123, 94, 140], m = Math.max(...H), X = v => 180 + v * 158;
H.forEach((v, i) => { const x = X(-1 + i * 2 / H.length); path(`M${x} 170h${316 / H.length - 1.5}v${-128 * v / m}h${-(316 / H.length - 1.5)}Z`, {fill:'neg', op:.75}); });
L.forEach(v => line(X(v), 176, X(v), 200, {c:'hot', sw:2.5})); t(180, 26, 'weights of Minnow', {c:'neg', size:14}); t(180, 226, 'the 16 allowed values of NF4', {c:'hot', size:14}); t(22, 250, '\u22121', {mono:true, c:'soft', size:13}); t(180, 250, '0', {mono:true, c:'soft', size:13}); t(338, 250, '+1', {mono:true, c:'soft', size:13});
```
Most weights are close to zero, so NF4 puts its 16 values close together there. Drawn from a real table of Minnow.
:::

## Where the memory goes

With [LoRA](@lora-run), the frozen weights need no slopes and no averages. They are only read. So the question is: how exactly must a number be stored if it is only read?

The answer of the QLoRA paper: four bits are enough, if you choose the 16 possible values well. The format is called **NF4**. Its values are not evenly spaced. They follow the bell curve that weights usually form.

The thin tables A and B stay in 16 or 32 bits. They must be exact, because they learn. In every step, the 4-bit numbers are turned back into 16-bit ones for the calculation, a block at a time.

| | 8 billion weights | 32 billion | 70 billion |
|---|---|---|---|
| Full training, BF16 (8 bytes) | 64 GB | 256 GB | 560 GB |
| LoRA, frozen part in BF16 (2 bytes) | 16 GB | 64 GB | 140 GB |
| QLoRA, frozen part in 4 bits (0.5 bytes) | 4 GB | 16 GB | 35 GB |

This is our own sum and the lower limit. Real totals are higher: each block of 64 weights keeps its own scale, the LoRA and the activations need room, and the token tables on the way in and out are not pressed. In Qwen3-8B these two hold 1.24 billion weights. In 16 bits they take 2.5 GB, which, with the LoRA, is why the picture shows 7 GB and not 4. The paper tuned a 65B model on one GPU with 48 GB. On [Tune a large model](@tune-large) you choose cards for it.

## Do it to Minnow

You can try the idea without a GPU. Here are the NF4 values, computed from the bell curve as the bitsandbytes library does it. Then every table of the four blocks is pressed into them, and a LoRA is trained on top.

```python run file=nf4.py
import torch
from minnow import load

bell = torch.distributions.Normal(0.0, 1.0)
above = bell.icdf(torch.linspace(0.9677083, 0.5, 9)[:-1])
below = -bell.icdf(torch.linspace(0.9677083, 0.5, 8)[:-1])
LEVELS = torch.cat([above, below, torch.zeros(1)]).sort().values
LEVELS = LEVELS / LEVELS.max()

def press(w, levels=LEVELS, block=64):
    x = w.reshape(-1, block)
    scale = x.abs().amax(1, keepdim=True)              # one scale per block
    nearest = ((x / scale)[..., None] - levels).abs().argmin(-1)
    return (levels[nearest] * scale).reshape(w.shape)

if __name__ == "__main__":
    print([round(v, 2) for v in LEVELS.tolist()])
    w = load().model.layers[1].mlp.up_proj.weight.data
    even = torch.linspace(-1, 1, 16)
    print(f"average weight {w.abs().mean():.4f}")
    print(f"average error, even steps {(press(w, even) - w).abs().mean():.4f}")
    print(f"average error, NF4        {(press(w) - w).abs().mean():.4f}")
```

The values stand close together near zero and far apart at the ends. With the same 4 bits, the average error is about 14% smaller than with even steps, because most weights are small.

::: predict The base now has only 16 values in each block. Can a LoRA still learn on it?
```python run with=nf4.py
import torch
from corpus import questions
from finetune import add_lora, chat, score, train
from make_chat import SEEN, pairs
from minnow import load, tokenizer
from nf4 import press

tok, model = tokenizer(), load()
for block in model.model.layers:
    for part in (block.self_attn, block.mlp):
        for layer in part.children():
            layer.weight.data = press(layer.weight.data)

torch.manual_seed(0)
every = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
model = add_lora(model, every, r=4, alpha=8)
rows = [chat(tok, q, a) for q, a in pairs(SEEN)]
log = train(model, rows, steps=300, lr=1e-3)
print(f"loss {log[0]:.2f} -> {sum(log[-10:]) / 10:.2f}")
print(f"right on people it trained on: {score(model, tok, questions(SEEN)):.0%}")
```
---
Yes. It answers 98% of the practised questions, close to the 100% of the exact base. The small errors of the rounded base don't disappear, but the LoRA learns **around** them, because it is trained on exactly this rounded model.
:::

## On a real GPU

Three additions turn a LoRA run into a QLoRA run: the 4-bit settings, `quantization_config` when the model is loaded, and `prepare_model_for_kbit_training`. The names come from the documentation of PEFT and transformers.

```python plain gpu
import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, BitsAndBytesConfig

config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,         # press the scales too
    bnb_4bit_compute_dtype=torch.bfloat16,  # calculate in 16 bits
)
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B",
                                             quantization_config=config)
model = prepare_model_for_kbit_training(model)
model = get_peft_model(model, LoraConfig(
    r=16, lora_alpha=32, target_modules="all-linear", task_type="CAUSAL_LM"))
```

The option `bnb_4bit_use_double_quant` saves another 0.4 bits for each weight. The prepare step turns every table that is not in 4 bits into 32-bit numbers, for safer training. For Qwen3-8B that costs another 2.5 GB. Every other step, from the data to the trainer, is the same as for LoRA.

::: trap QLoRA is not faster
It saves memory, not time. Turning 4-bit numbers back into 16-bit ones is extra work in every step. If the model fits on your card with plain LoRA, use plain LoRA.
:::

::: hand How large a model fits on 16 GB?
Leave 6 GB for the LoRA, the activations and the rest. How many billion weights can lie frozen in 4 bits in the other 10 GB?
---
10 GB / 0.5 bytes = 20 billion weights by the simple sum. Real files need a little more than 4 bits for each weight, so think of a model of about 14 billion. The documentation gives an example that fits this: Llama with 13 billion weights on a 16 GB card, with rows of 1,024 tokens and a batch of 1.
:::

::: quiz Which numbers are stored in 4 bits in QLoRA?
- [ ] The LoRA tables A and B, because they are small
- [x] The frozen weights of the base model
- [ ] The slopes and the averages of the optimiser
---
The frozen weights are the largest part, and they are only read. What learns must be able to change by tiny amounts, and 16 fixed values can't do that.
:::

::: recap
- QLoRA is a frozen 4-bit base with an exact LoRA on top.
- NF4 places its 16 values where most weights are.
- About half a byte for each weight, plus LoRA and activations.
- Use it when memory is the limit, not to save time.
:::
