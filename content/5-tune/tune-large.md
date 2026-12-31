---
title: Tune 70 billion weights, or a trillion
lead: "The method is the same as for a small model. What changes is where the weights sit: pressed into one GPU, cut over eight, or on the machines of a service that sells training by the token."
docs: PEFT, FSDP | https://raw.githubusercontent.com/huggingface/peft/v0.22.0/docs/source/accelerate/fsdp.md; TRL, PEFT integration | https://raw.githubusercontent.com/huggingface/trl/v1.21.0/docs/source/peft_integration.md; TRL, distributing training | https://raw.githubusercontent.com/huggingface/trl/v1.21.0/docs/source/distributing_training.md
---
::: strip
```fig w=720 h=300 alt="Three ways to tune a large model: one GPU with the weights in 4 bits, eight GPUs with one eighth of the weights each, or a service where you send only data." cap="The three ways. The more memory a model needs, the further right you go."
t(120, 26, '1. press it', {b:true}); t(364, 26, '2. cut it', {b:true}); t(604, 26, '3. send the data', {b:true});
chip(40, 48, 160, 104, {on:40, hbm:4}); t(120, 180, 'all weights in 4 bits\n+ LoRA', {size:14}); t(120, 236, 'up to about 70B\non one 80 GB GPU', {size:14, c:'soft'});
[0,1,2,3,4,5,6,7].forEach(i => chip(264 + (i % 4) * 51, 48 + Math.floor(i / 4) * 54, 46, 48, {nx:3, ny:4, hbm:2})); t(364, 180, 'each GPU holds one eighth\n+ LoRA', {size:14}); t(364, 236, 'up to a few hundred billion\non one server', {size:14, c:'soft'});
box(500, 62, 70, 74, 'your\nrows', {fill:'sand', size:15}); arrow([576, 99], [612, 99], {c:'hot', sw:2.5}); whale(664, 99, .42); t(604, 180, 'pay for each million\ntokens of training', {size:14}); t(604, 236, 'any size that is\non their list', {size:14, c:'soft'});
```
:::

## First: do you need a large one?

Tuning a large model is the smaller part of the bill. Afterwards somebody must **run** it. A 70B model in 8 bits needs about 70 GB of weights, so an 80 GB GPU day and night. At Runpod's price for an H100 SXM of [$4.39 an hour](https://www.runpod.io/pricing) (read on 31 December 2026) that is $3,161 in a month of 30 days.

So try these first, in this order: the large model with a [good prompt](@need-tuning) and no tuning; a tuned [small model](@tune-small) on the same test; and a small model that [learns from the large one](@distil). Go on only if all three miss your goal, and you have a [test](@judge-tuning) that shows by how much.

## How much memory

Here is the sum for a dense model of 70.6 billion weights, with 80 blocks of width 8,192, as in the Llama family.

```python run
layers, rest = 68.45, 2.10        # billions: in blocks, in the two word tables
lora = 0.207                      # rank 16 on all layers
kept = 1 * 2048 * 8192 * 80 * 2 / 1e9        # 1 row of 2,048 tokens, in GB

full = 8 * (layers + rest)
half = 2 * (layers + rest) + 16 * lora
four = 4.13 / 8 * layers + 2 * rest + 8 * lora
print(f"all weights, BF16: {full:4.0f} GB in total")
print(f"LoRA, base BF16:   {half:4.0f} GB in total")
print(f"QLoRA:             {four:4.0f} GB in total")
print(f"+ {kept:.1f} GB on each GPU for the inputs of the blocks")
for n in (2, 4, 8):
    print(f"LoRA over {n} GPUs: {half / n + kept:.0f} GB on each")
```

The PEFT guide counts for Llama 2 70B: sixteen 80 GB GPUs to train all weights, eight with a sharded LoRA, and two with QLoRA, each of these two with its own copy of the model. It also shows the limit of saving: QLoRA cut over **two 24 GB cards**, with a part moved to the computer's memory, used 19.6 GB on each card and 107 GB of ordinary memory. That works, but slowly.

## Way 1: press it into one GPU

The script is the one from [the small recipe](@tune-small). Change four lines.

```python plain gpu
model="meta-llama/Llama-3.3-70B-Instruct",       # its licence asks you to agree
per_device_train_batch_size=1,
gradient_accumulation_steps=16,
max_length=2048,
```

You need 41 GB for the numbers, 3 GB for one row, and working room. A 48 GB card is at its limit. Take 80 GB (H100, A100) or 96 GB (RTX PRO 6000).

::: hand One hour or one day?
1.5 million training tokens (1,000 rows × 500 tokens × 3) on one H100. Take 6 calculations per weight and token, a third more for checkpointing, and a quarter of its FP16 peak of 990 × 10¹² per second.
---
6 × 70.6 × 10⁹ × 1.5 × 10⁶ × 4/3 = 8.5 × 10¹⁷ calculations. Divided by 2.5 × 10¹⁴ per second that is 3,420 seconds, so **about one hour**.

4-bit layers are slower, and downloading 141 GB, testing and merging take time too. Plan four hours: 4 × $4.39 = **$17.56**. The quarter is a guess. Measure 20 steps and calculate again.
:::

## Way 2: cut it over eight

With LoRA in 16 bits, no single GPU of 80 GB holds the base. **Sharding** gives each GPU one part of every table. Just before a block is calculated, the GPUs send each other the missing parts, and afterwards they forget them. PyTorch calls this [FSDP](@many-gpu-training).

::: steps One block, eight GPUs (four are drawn)
```fig h=220 alt="At rest: each of four GPUs holds a different quarter of block 1."
t(180, 24, 'at rest: one part each', {b:true});
for (let g = 0; g < 4; g++) { box(20 + g * 82, 48, 74, 116, '', {}); for (let p = 0; p < 4; p++) box(28 + g * 82, 56 + p * 25, 58, 20, '', {fill: p === g ? 'neg' : 'n', c: p === g ? 'n' : 'line', r:3}); t(57 + g * 82, 188, 'GPU ' + (g + 1), {size:14}); }
```
Each GPU keeps its own part of every block.

```fig h=220 alt="Gather: before calculating block 1 every GPU receives the other three quarters."
t(180, 24, 'before block 1: gather', {b:true});
for (let g = 0; g < 4; g++) { box(20 + g * 82, 48, 74, 116, '', {}); for (let p = 0; p < 4; p++) box(28 + g * 82, 56 + p * 25, 58, 20, '', {fill: p === g ? 'neg' : 'hot', r:3}); t(57 + g * 82, 188, 'GPU ' + (g + 1), {size:14}); }
```
The others arrive over the fast link between the GPUs.

```fig h=220 alt="Calculate: every GPU runs block 1 on its own rows of data."
t(180, 24, 'calculate, each with its own rows', {b:true});
for (let g = 0; g < 4; g++) { box(20 + g * 82, 48, 74, 116, 'block 1', {fill:'pos', sub:'row ' + (g + 1)}); t(57 + g * 82, 188, 'GPU ' + (g + 1), {size:14}); }
```
Every GPU has the whole block for a moment. So four GPUs read four rows at once.

```fig h=220 alt="Release: the gathered parts are dropped and block 2 is next."
t(180, 24, 'forget, then block 2', {b:true});
for (let g = 0; g < 4; g++) { box(20 + g * 82, 48, 74, 116, '', {}); for (let p = 0; p < 4; p++) box(28 + g * 82, 56 + p * 25, 58, 20, '', {fill: p === g ? 'neg' : 'n', c: p === g ? 'n' : 'line', r:3}); t(57 + g * 82, 188, 'GPU ' + (g + 1), {size:14}); }
```
The memory is free again, and the next block comes.
:::

In TRL the same script gets two more settings, and you start it with `torchrun`, one process for each GPU:

```python plain gpu
# in SFTConfig, and without quantization_config:
fsdp=True,
fsdp_config={"version": 2, "reshard_after_forward": True,
             "auto_wrap_policy": "TRANSFORMER_BASED_WRAP",
             "cpu_ram_efficient_loading": True,
             "activation_checkpointing": True},
activation_checkpointing=False,           # FSDP does it, not both
# and before trainer.save_model(), so that one whole adapter is written:
if trainer.is_fsdp_enabled:
    plugin = trainer.accelerator.state.fsdp_plugin
    plugin.set_state_dict_type("FULL_STATE_DICT")
```

```sh plain gpu
$ torchrun --standalone --nproc_per_node 8 tune.py
```

The real batch is now rows × accumulation × **8**. LoRA dislikes large batches, so lower the accumulation: 1 row × 2 × 8 GPUs = 16. Rent the eight GPUs in **one** server with NVLink. Over a slow network the gathering would take longer than the calculating.

::: trap An expert model that learns with its attention only
In a [mixture of experts](@experts) most weights sit in the experts, often stored as one large block that is not an ordinary layer. We built two empty models and asked PEFT 0.22 for `"all-linear"`. On the Qwen3 kind it reached the experts. On **gpt-oss** it put LoRAs on the attention only and gave no warning. That can be enough, but you should know it. Print the names before you pay: `[n for n, p in model.named_parameters() if p.requires_grad]`. For other tables, `LoraConfig` has `target_parameters`.

Two more surprises with gpt-oss: its small 4-bit file cannot be trained as it is, so TRL unpacks it. TRL's guide says 13 GB become about 42 GB for the 20B model. For the 120B model, count with 2 × 117 = 234 GB.
:::

## Way 3: pay by the token

For a one-time job this is often the cheapest way. You send rows, the service owns the GPUs, and the result is a tuned model or an adapter on its side. Prices read on 31 December 2026:

| Model | Service | Per million training tokens | Our 1.5 million cost |
|---|---|---|---|
| Qwen3.8-27B | [Tinker](https://thinkingmachines.ai/tinker/pricing/) (its prices of 19 October) | $4.10 | $6.15 |
| Llama 3.3 70B | [Together](https://www.together.ai/pricing) | $2.03, minimum $4 | $4 |
| gpt-oss-120B | Together | $2.50, minimum $6 | $6 |
| GLM-5.3 | Together | $40, minimum $60 | $60 |
| Kimi K3 (2.8 trillion) | [Fireworks](https://fireworks.ai/pricing) | $32.55 | $48.83 |

Four dollars for the 70B model, against about eighteen for four hours on a rented H100. Ask four questions before you send anything: May I **download** the adapter? What does it cost to **run** the result there? Where is my data kept, and for how long? What happens when they retire the base model? The last one is real: OpenAI [announced](https://developers.openai.com/api/docs/guides/supervised-fine-tuning.md) that its customers could start new fine-tuning jobs only until 15 December 2026.

## A trillion weights on your own machines

For 1,000 billion weights the base alone is 2,000 GB in BF16. A server with eight H200 has 8 × 141 = 1,128 GB. So you need two servers for the weights with almost no room, three or more in practice, a fast network between them, and people who have done it. Tools for this are torchtitan, NeMo and Megatron, not a script on a page.

It is a job for companies that train every week. Everybody else takes way 3, a smaller model, or no tuning.

## The recipe in one list

1. Baseline of the large model with your best prompt, through an API. It costs cents.
2. The whole pipeline on a **small** model of the same family first: same data, same template, same test.
3. Choose the way by the memory sum. Up to about 70B: one GPU with QLoRA. Up to a few hundred billion: one server with sharded LoRA. Beyond: a service.
4. Run 20 steps. Check memory, speed, and which layers have a LoRA. Calculate the bill.
5. Train with copies saved to storage **outside** the machine, so that a crash costs minutes.
6. Judge against the baseline **and** the tuned small model.
7. Decide where it will run before you merge: [one server](@big-one-server), [many](@big-many-servers), or an adapter at a service.

::: exercise Choose for three teams
(a) 400 rows, a 70B model, once. (b) The same, but the data may not leave your own rented server in India. (c) New data every week, a 120B expert model, a server with eight H100 already there.
---
(a) Way 3, for the minimum price of $4. (b) Way 1: QLoRA on one H100 in an Indian data centre, for example at E2E for ₹379.05 an hour plus tax. (c) Way 2: the 234 GB of gpt-oss-120b over eight GPUs is about 29 GB on each, and the server is paid for anyway.
:::

::: quiz Your QLoRA run of a 70B model stops on a 48 GB card when the first long text comes. What is the best first change?
- [x] A shorter `max_length`
- [ ] A smaller rank, 8 in place of 16
- [ ] A lower learning rate
---
One row of 2,048 tokens keeps 2.7 GB of block inputs. Half the length saves half of that. Rank 8 in place of 16 saves only about 0.8 GB, because the thin tables are already small.
:::

::: recap
- Running a large model costs more than tuning it. Try prompts, a small model and distillation first.
- 70B: about 41 GB with QLoRA, 144 GB with LoRA, 564 GB with all weights, plus room.
- Sharding gives each GPU one part and gathers a block just in time.
- With expert models, check which weights really have a LoRA.
- For a single job, a service that charges by the token is usually cheapest.
:::
