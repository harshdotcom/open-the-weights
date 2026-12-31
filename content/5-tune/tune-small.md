---
title: Recipe for a small model
lead: "From a file of examples to a tuned 8B model on one rented GPU, in eight steps. The same script first runs on Minnow, on your own processor, so that you find the mistakes before you pay."
docs: TRL, PEFT integration | https://raw.githubusercontent.com/huggingface/trl/v1.21.0/docs/source/peft_integration.md; TRL, SFT trainer | https://raw.githubusercontent.com/huggingface/trl/v1.21.0/docs/source/sft_trainer.md; Transformers, bitsandbytes | https://raw.githubusercontent.com/huggingface/transformers/main/docs/source/en/quantization/bitsandbytes.md
---
::: strip
```fig w=720 h=280 alt="Memory to tune Qwen3-8B: all weights about 67 GB, LoRA about 18 GB, QLoRA about 8 GB, before working room, compared with GPUs of 16, 24 and 80 GB." cap="Qwen3-8B, 2 rows of 2,048 tokens at once. Lines show the memory of real GPUs. Leave 3 to 5 GB of working room on top of each bar."
const X = v => 150 + v * 6.4;
[[16,'16'],[24,'24'],[80,'80 GB']].forEach(([v, l]) => { line(X(v), 34, X(v), 214, {c:'hot', dash:true}); t(X(v), 24, l, {c:'hot', size:14, mono:true}); });
[['all weights', [[16.4,'neg','weights'],[16.4,'sand','gradients'],[32.7,'sand','AdamW, two numbers each'],[1.2,'pos']], 'about 67'], ['LoRA', [[16.4,'neg','weights'],[.7,'sand'],[1.2,'pos']], 'about 18'], ['QLoRA', [[6.1,'neg'],[.35,'sand'],[1.2,'pos']], 'about 8']].forEach(([n, p, s], i) => { const y = 48 + i * 58; t(136, y + 26, n, {a:'end', b:true}); let x = 0; p.forEach(([v, c, l]) => { box(X(x) + .5, y, v * 6.4 - 1, 40, l ?? '', {fill:c, r:2, size:14}); x += v; }); t(i ? X(24) + 12 : X(x) + 8, y + 26, s, {a:'start', mono:true, size:14, c:'soft'}); });
t(150, 246, 'The thin last part of each bar: inputs of each block, kept for the way back', {a:'start', size:13.5, c:'soft'});
```
:::

## Step 1: choose the size of the job

This recipe is for models of 1 to 9 billion weights. Begin with the smallest model that nearly does your task with a [good prompt](@need-tuning). As examples we take two plain text models, both Apache 2.0: **SmolLM3-3B** and **Qwen3-8B**. Newer ones such as Qwen3.5-9B work in the same way, but also contain a part for images.

How much memory? The sum has [four parts](@save-memory): weights, new numbers, kept inputs, working room.

```python run
def memory(name, layers, rest, lora, width, blocks, rows=2, length=2048):
    """Parts in billions of numbers. Result in GB, without working room."""
    kept = rows * length * width * blocks * 2 / 1e9     # inputs of each block
    print(f"{name}: all weights {8 * (layers + rest) + kept:.0f},"
          f" LoRA {2 * (layers + rest) + 16 * lora + kept:.0f},"
          f" QLoRA {4.13 / 8 * layers + 2 * rest + 8 * lora + kept:.0f}")

# rest: the embedding table and the output layer, which stay in 16 bits
memory("SmolLM3-3B", 2.812, 0.263, 0.0302, 2048, 36)
memory("Qwen3-8B  ", 6.946, 1.245, 0.0437, 4096, 36)
```

All weights in BF16 need 8 bytes each: weight, gradient, and two numbers for AdamW. With LoRA the base needs 2 bytes, and only the new numbers need the rest. With [QLoRA](@qlora) the layers need about 4.13 bits per number.

| Your GPU | What fits, with some room | Price per hour, read on 31 December 2026 |
|---|---|---|
| Free notebook, about 16 GB | 3B with LoRA, 8B with QLoRA | [Kaggle](https://www.kaggle.com/docs/efficient-gpu-usage.md): 30 hours a week free |
| 24 GB (L4, RTX 4090) | 8B with QLoRA in comfort, with LoRA barely | L4: [₹49 + tax](https://www.e2enetworks.com/pricing.md) at E2E. RTX 4090: [$0.89](https://www.runpod.io/pricing) at Runpod |
| 80 GB (A100) | 3B with all weights, 8B with LoRA in comfort | [₹189 + tax](https://www.e2enetworks.com/pricing.md) at E2E, [$2.09](https://www.runpod.io/pricing) at Runpod |

## Step 2: data, split and baseline

Put your rows in two files, one JSON object in each line. A few hundred [clean](@data-clean) rows are a good start.

```json
{"prompt": [{"role": "user", "content": "Where is my parcel 4471?"}], "completion": [{"role": "assistant", "content": "Your parcel is on its way ..."}]}
```

Then run the **untuned** model on your test questions with your best prompt, and [write the score down](@judge-tuning). Without this number you will never know if the work was worth it.

## Step 3: the whole script, first on Minnow

This is the real TRL library with a real LoRA. Only the model is tiny. A wrong template, a wrong column name or a wrong path shows up here, for free.

```python run hl=18-19,32,36-37
import contextlib, io, datasets, torch, transformers
from datasets import Dataset
from peft import LoraConfig
from transformers import PreTrainedTokenizerFast
from trl import SFTConfig, SFTTrainer
from make_chat import HELD, SEEN, pairs

datasets.disable_progress_bars()
transformers.logging.disable_progress_bar()
tok = PreTrainedTokenizerFast(tokenizer_file="tokenizer.json",
                              eos_token="<|end|>", pad_token="<|end|>")
tok.chat_template = (                    # a real model brings its own
    "{% for m in messages %}{% if m.role == 'user' %}<|user|>{{ m.content }}"
    "<|model|>{% else %}{{ m.content }}<|end|>{% endif %}{% endfor %}")

def rows(people):
    return Dataset.from_list([
        {"prompt": [{"role": "user", "content": q}],
         "completion": [{"role": "assistant", "content": a}]}
        for q, a in pairs(people)])

trainer = SFTTrainer(
    model="minnow-base",
    args=SFTConfig(
        output_dir="out", num_train_epochs=6, learning_rate=2e-3,
        per_device_train_batch_size=8, gradient_accumulation_steps=2,
        max_length=64, eval_strategy="epoch", report_to="none",
        use_cpu=True, bf16=False, disable_tqdm=True),
    train_dataset=rows(SEEN),
    eval_dataset=rows(HELD),
    processing_class=tok,
    peft_config=LoraConfig(r=4, lora_alpha=8, target_modules="all-linear"),
)
trainer.model.print_trainable_parameters()
one = trainer.train_dataset[0]
print("the model reads: ", tok.decode(one["input_ids"]))
print("and learns only: ", tok.decode([i for i in one["labels"] if i != -100]))

with contextlib.redirect_stdout(io.StringIO()):       # hide the long log
    trainer.train()
print("loss on new people, each epoch:",
      *(round(h["eval_loss"], 2) for h in trainer.state.log_history
        if "eval_loss" in h))
model = trainer.model.merge_and_unload().eval()
ids = tok.apply_chat_template([{"role": "user", "content":
                                "What is the work of Zoya?"}],
                              return_tensors="pt")
out = model.generate(**ids, max_new_tokens=12, do_sample=False)
print("answer:", tok.decode(out[0, ids["input_ids"].shape[1]:]))
```

The two lines "reads" and "learns only" are the most useful check there is. Print them in every project. If the second one contains the question, or lacks the end mark, stop and [repair the format](@data-format).

## Step 4: rent and install

Follow the [safe first rental](@rent-first-gpu): a spending limit, an alarm, a disk that is large enough. Qwen3-8B is a download of 16.4 GB.

```sh plain gpu
$ pip install "trl==1.21.0" "peft==0.22.0" "bitsandbytes==0.51.0"
$ nvidia-smi
```

## Step 5: the same script for Qwen3-8B, with QLoRA

```python plain gpu file=tune.py
import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

data = load_dataset("json", data_files={"train": "train.jsonl",
                                        "validation": "validation.jsonl"})
trainer = SFTTrainer(
    model="Qwen/Qwen3-8B",
    args=SFTConfig(
        output_dir="out",
        num_train_epochs=3,
        learning_rate=2e-4,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=8,
        max_length=2048,
        activation_checkpointing=True,
        model_init_kwargs={"dtype": torch.bfloat16},
        eval_strategy="steps", eval_steps=50,
        save_strategy="steps", save_steps=50,
        load_best_model_at_end=True, metric_for_best_model="eval_loss",
        report_to="none"),
    train_dataset=data["train"],
    eval_dataset=data["validation"],
    quantization_config=BitsAndBytesConfig(      # leave out for plain LoRA
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16),
    peft_config=LoraConfig(r=16, lora_alpha=32, target_modules="all-linear"),
)
trainer.train()
trainer.save_model("my-adapter")
```

Qwen3 can [think before it answers](@thinking-models). Its template puts an empty thinking part in front of your answers. So ask the tuned model in the same way: `apply_chat_template(..., enable_thinking=False)`. Other models have other habits. SmolLM3, for example, adds no empty thinking part in its normal setting, so ask it **without** this option. This is one more reason to print a row.

::: trap "TRL loads the model as it is on disk"
It does not. If you give the trainer a model by name and say nothing about the number format, it loads **FP32**, which is twice the size of the file. Without the 4-bit setting, Qwen3-8B then needs 32.8 GB for the weights alone, and a 24 GB GPU stops before the first step. That is why the line `model_init_kwargs={"dtype": torch.bfloat16}` is there. An older GPU without BF16 needs `bf16=False, fp16=True`, and `torch.float16` in both places.
:::

## Step 6: watch the first ten minutes

- **Memory**: `nvidia-smi` in a second window. If it stops with "out of memory", halve the batch and double the accumulation. Then shorten `max_length`.
- **Loss**: it should fall within the first 20 to 50 steps. If not, see [What a loss curve is telling you](@read-curves).
- **Time**: measure 20 steps and multiply. Then you know the bill.

::: hand What will it cost?
1,000 rows of 500 tokens, 3 epochs, on an RTX 4090 at $0.89 an hour. Training takes about 6 calculations per weight and token, and a third more for checkpointing. The GPU has a peak of 330 × 10¹² per second (FP16). Suppose it reaches a quarter of that.
---
Tokens: 1,000 × 500 × 3 = 1.5 million. Calculations: 6 × 8.19 × 10⁹ × 1.5 × 10⁶ × 4/3 = 9.8 × 10¹⁶. Time: 9.8 × 10¹⁶ / (0.25 × 330 × 10¹²) = 1,190 seconds, about **20 minutes**.

Add the download, the baseline and the test, and rent for two hours: **$1.78**. This is an estimate with a guessed quarter, and 4-bit layers slow it down. Your 20 measured steps are worth more.
:::

A managed service is an alternative without any server. Together lists $0.34 per million training tokens for Qwen3.5 9B, with a [minimum of $4](https://www.together.ai/pricing) for a job. For our 1.5 million tokens you pay the minimum.

## Step 7: merge, step 8: judge

Load the base again in 16 bits, [merge](@merge-export), save it with the tokenizer, and copy the folder to your own storage. Then run the same test as in step 2, once. Look at gained and lost answers, and at some questions that have [nothing to do with the task](@forgetting). Then **delete the machine and its disk**.

## Other tools for the same recipe

| Tool | You write | Good when |
|---|---|---|
| TRL + PEFT | Python, as above | You want to see and change each part |
| Unsloth | Nearly the same Python, model loaded by `FastLanguageModel` | One GPU, little memory. It claims 2× the speed with 70% less memory |
| Axolotl | One YAML file | You want settings in a file that you can compare and repeat |
| LlamaFactory | YAML or a web page | You prefer to click |

The recipe as an Axolotl file, shortened as in its own guide, with the values above:

```yaml
base_model: Qwen/Qwen3-8B
load_in_4bit: true
adapter: qlora
lora_r: 16
lora_alpha: 32
learning_rate: 0.0002
datasets:
  - path: teknium/GPT4-LLM-Cleaned    # put your own here
    type: alpaca
val_set_size: 0.1
output_dir: ./out
```

::: exercise Will it fit on 24 GB?
You want plain LoRA (no 4-bit) for Qwen3-8B with 4 rows of 4,096 tokens at once. Do the sum. What would you change?
---
Weights 16.4 GB. New numbers 0.0437 × 16 = 0.7 GB. Kept inputs: 4 × 4,096 × 4,096 × 36 × 2 bytes = 4.8 GB. Together 21.9 GB, before working room. On a 24 GB card this will most likely stop.

Use 1 row at once with four times the accumulation: the kept inputs fall to 1.2 GB and the total to 18.3 GB. Or use QLoRA.
:::

::: quiz The script runs on Minnow but stops on the GPU with "out of memory" while loading. What do you look at first?
- [ ] The learning rate
- [x] The number format in which the model is loaded
- [ ] The number of rows in the data
---
While loading, only the weights take memory. If they are loaded in FP32 they need twice the space of the file. Rows and rate play no part yet.
:::

::: recap
- Smallest model that nearly works, a few hundred clean rows, a written baseline.
- 8B on one GPU: about 8 GB with QLoRA, 18 GB with LoRA, 67 GB with all weights, plus room.
- Test the script on a tiny model first, and print one row as the model sees it.
- Set the number format yourself, watch the first ten minutes, delete the machine at the end.
:::
