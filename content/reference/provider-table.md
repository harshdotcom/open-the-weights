---
title: What providers charge
lead: "The price of one GPU for one hour at every provider this course could read, with the rules that change the bill. Press a column head to sort by it."
---
The pages were opened on 31 December 2026. Some came as a stored copy, so each row says from which day the price is: "30 Dec" and "27 Oct" are days of 2026, "no date" means that the copy did not say. **Prices move every week. Open the link in the first column before you pay.**

- Prices are in US dollars without tax, in rupees where you see ₹. We did not convert one into the other.
- **calc** marks our own division: a server of 8 GPUs divided by 8, or a price per second times 3,600.
- **-** means that no price was listed, or that none could be read.
- We never rented from these companies for this course. The table reports what their pages say, and is not a recommendation.

## Seven ways to get a model running

| Way | You rent | You pay by | Suits |
|---|---|---|---|
| Big cloud | a machine inside a full cloud | second or hour, plus disk and network | company work, data that is already there |
| GPU cloud | a machine or cluster built for GPUs | minute or hour | long training, steady serving |
| Marketplace | a machine of one of many owners | second | cheap experiments, no private data |
| Serverless GPU | a GPU only while your code runs | second or minute | traffic that comes and goes |
| Model API | nothing, you send tokens | million tokens | most apps, the first version |
| Managed fine-tuning | one training job | million tokens trained | LoRA without a server |
| Free notebook | a shared GPU in the browser | free, or credits | learning |

"Suits" is our advice. The lesson on [types of provider](@provider-types) goes through all seven.

## One GPU for one hour, on demand

::: sortable
| Provider | Kind | L4 | L40S | A100 | H100 | H200 | B200 | Price from |
|---|---|---|---|---|---|---|---|---|
| [Lambda](https://lambda.com/pricing) | GPU cloud | - | - | $3.19 | $4.59 | - | $7.69 | 30 Dec |
| [CoreWeave](https://www.coreweave.com/pricing) | GPU cloud | - | $3.30 calc | $4.24 calc | $8.07 calc | $8.14 calc | $14.38 calc | 30 Dec |
| [Nebius](https://nebius.com/prices) | GPU cloud | - | $1.55 | - | $4.50 | $5.40 | $8.50 | 30 Dec |
| [Crusoe](https://www.crusoe.ai/cloud/pricing) | GPU cloud | - | $1.50 | $2.30 | $4.50 | $5.40 | $8.50 | no date |
| [Together clusters](https://www.together.ai/pricing) | GPU cloud | - | - | - | $3.99 | $5.99 | $9.29 | 30 Dec |
| [Hyperstack](https://www.hyperstack.cloud/gpu-pricing) | GPU cloud | - | - | $1.40 | $3.84 | $5.00 | $7.00 | 30 Dec |
| [Runpod](https://www.runpod.io/pricing) | marketplace | $0.69 | $1.09 | $2.19 | $4.39 | $5.29 | $8.99 | no date |
| [Lightning AI](https://lightning.ai/pricing) | studio in the browser | $0.79 | $3.54 | - | - | $4.50 | - | 30 Dec |
| [AWS, booked block](https://aws.amazon.com/ec2/capacityblocks/pricing/) | big cloud | - | - | - | $5.97 | $6.87 | $14.21 | 30 Dec |
| [Google Cloud](https://cloud.google.com/products/compute/pricing/accelerator-optimized) | big cloud | $0.71 | - | $5.07 | $11.68 calc | $10.60 calc | - | 27 Oct |
:::

- **A100** is the 80 GB version. Where a page lists two kinds of card, the table has the SXM one. The PCIe cards cost less: H100 PCIe $2.89 at Runpod and $2.70 at Hyperstack, A100 PCIe $2.09 at Runpod and $2.00 at Crusoe.
- **Hyperstack** lists the A100 from $1.40 to $1.75. **Nebius** says "from" $1.55 for the L40S.
- **CoreWeave** sells most GPUs in servers of 8, so you pay for all 8. **Google** rents H100 and H200 only as servers of 8 in this list, and its price includes the processor and memory of the machine. The Google page did not say which region the price is for.
- **Google's A100** row is the machine a2-ultragpu-1g. The price page named the chip but not its memory.
- **AWS** prices here are for Capacity Blocks: you book fixed days and pay up front. The page says that B200 rises to $15.63 on 7 January 2027, except in Mumbai and Hyderabad. The on-demand prices of AWS could not be read.
- **Crusoe** shows names and prices in two separate lists. We matched them by their order.

## Cheaper, if it may be taken away

::: sortable
| Provider | L4 | L40S | A100 | H100 | H200 | Price from |
|---|---|---|---|---|---|---|
| [CoreWeave](https://www.coreweave.com/pricing) | - | $1.13 calc | $1.38 calc | $2.78 calc | $2.96 calc | 30 Dec |
| [Nebius, from](https://nebius.com/prices) | - | - | - | $0.79 | $0.79 | 30 Dec |
| [Hyperstack](https://www.hyperstack.cloud/gpu-pricing) | - | - | $1.08 | $2.00 | - | 30 Dec |
| [Together](https://www.together.ai/pricing) | - | - | - | $2.00 | - | 30 Dec |
| [Google Cloud](https://cloud.google.com/products/compute/pricing/accelerator-optimized) | $0.42 | - | $3.01 | $5.70 calc | $6.36 calc | 27 Oct |
:::

Spot machines (also called preemptible) are spare ones. The provider can take yours back with little warning, so [save your work often](@rent-first-gpu). Nebius says that its price moves. Runpod's own pages disagree about whether it still sells spot.

Longer promises are cheaper too. Examples: Together asks $3.69 for an H100 reserved for 3 to 30 days, and Google asks $8.03 calc for an H100 with a promise of one year.

## Other chips by the hour

::: sortable
| Chip | Provider | Price | Price from |
|---|---|---|---|
| A100 40 GB | [Lambda](https://lambda.com/pricing) | $1.99 | 30 Dec |
| A100 40 GB | [AWS, booked block, US only](https://aws.amazon.com/ec2/capacityblocks/pricing/) | $1.70 | 30 Dec |
| A100 (a2-highgpu-1g) | [Google Cloud](https://cloud.google.com/products/compute/pricing/accelerator-optimized) | $3.67 | 27 Oct |
| B300 | [Lambda](https://lambda.com/pricing) | $9.50 | 30 Dec |
| B300 | [Nebius](https://nebius.com/prices) | $9.50 | 30 Dec |
| B300 | [Crusoe](https://www.crusoe.ai/cloud/pricing) | $9.90 | no date |
| B300 | [Together](https://www.together.ai/pricing) | $11.49 | 30 Dec |
| B300 | [AWS, booked block](https://aws.amazon.com/ec2/capacityblocks/pricing/) | $16.15 | 30 Dec |
| H200 (p5en) | [AWS, booked block](https://aws.amazon.com/ec2/capacityblocks/pricing/) | $7.90 | 30 Dec |
| RTX PRO 6000 | [Nebius](https://nebius.com/prices) | $1.80 | 30 Dec |
| RTX PRO 6000 | [Google Cloud](https://cloud.google.com/products/compute/pricing/accelerator-optimized) | $4.50 | 27 Oct |
| RTX PRO 6000 | [Cloud Run (serverless)](https://cloud.google.com/run/pricing) | $1.31 calc | 27 Oct |
| L40 | [CoreWeave](https://www.coreweave.com/pricing) | $2.65 calc | 30 Dec |
| L40 | [Hyperstack](https://www.hyperstack.cloud/gpu-pricing) | $1.00 | 30 Dec |
| AMD MI300X | [Crusoe](https://www.crusoe.ai/cloud/pricing) | $3.45 | no date |
| RTX 4090 | [Runpod](https://www.runpod.io/pricing) | $0.89 | no date |
| RTX 4090 | [Beam (serverless)](https://www.beam.cloud/pricing.md) | $0.69 | no date |
| RTX 5090 | [Runpod](https://www.runpod.io/pricing) | $1.39 | no date |
| A10 | [Modal (serverless)](https://modal.com/pricing) | $0.99 calc | 30 Dec |
| A10G | [Baseten (serverless)](https://www.baseten.co/pricing/) | $1.21 | 31 Dec |
| A10G | [Hugging Face Jobs](https://huggingface.co/docs/hub/jobs-pricing) | $1.00 | 19 Dec |
| T4 | [Hugging Face Jobs](https://huggingface.co/docs/hub/jobs-pricing) | $0.40 | 19 Dec |
| T4 | [Hugging Face Endpoints](https://huggingface.co/pricing) | $0.50 | 30 Dec |
| Trainium | [AWS, booked block](https://aws.amazon.com/ec2/capacityblocks/pricing/) | $0.60 | 30 Dec |
| Trainium2 | [AWS, booked block](https://aws.amazon.com/ec2/capacityblocks/pricing/) | $2.24 | 30 Dec |
| TPU v5e | [Google Cloud](https://cloud.google.com/tpu/pricing) | $1.20 | 27 Oct |
| TPU v6e Trillium | [Google Cloud](https://cloud.google.com/tpu/pricing) | $2.70 | 27 Oct |
| TPU v5p | [Google Cloud](https://cloud.google.com/tpu/pricing) | $4.20 | 27 Oct |
| TPU v7 Ironwood | [Google Cloud](https://cloud.google.com/tpu/pricing) | $12.00 | 27 Oct |
:::

## What else is on the bill

::: sortable
| Provider | Billed by | Disk | Data out | Watch out |
|---|---|---|---|---|
| [Lambda](https://lambda.com/pricing) | one minute | $0.20 per GiB, a month | free | clusters: 16 GPUs for 2 weeks |
| [CoreWeave](https://www.coreweave.com/pricing) | hour (step not stated) | $0.07 per GB, a month | free | mostly servers of 8 GPUs |
| [Nebius](https://nebius.com/prices) | GPU-hour | from $0.053 per GiB, a month | free from machines | standard object storage: $0.015 per GiB out |
| [Crusoe](https://www.crusoe.ai/cloud/pricing) | hour or second | $0.08 per GiB, a month | free | reserved prices through sales |
| [Together](https://www.together.ai/pricing) | GPU-hour | $0.16 per GiB, a month | not listed | reserved H100 from $3.45 |
| [Hyperstack](https://www.hyperstack.cloud/gpu-pricing) | one minute | $0.07 per GB, a month, calc | free | public address costs extra |
| [Runpod](https://www.runpod.io/pricing) | one second | $0.10 per GB, a month | free | a stopped disk costs $0.20 |
| [Vast.ai](https://vast.ai/pricing) | one second | set by each host | charged, in and out | storage is billed until you delete |
| [Prime Intellect](https://www.primeintellect.ai/compute/nvidia-h100s) | one minute | not read | not read | machine deleted when credit ends |
| [AWS](https://aws.amazon.com/ec2/pricing/on-demand/) | one second | billed while stopped | 100 GB a month free | at least 60 seconds |
| [Google Cloud](https://cloud.google.com/compute/gpus-pricing) | one second | not read | $0.085 per GiB from Mumbai | at least 1 minute |
| [Lightning AI](https://lightning.ai/pricing) | one second | 50 GB free | not read | big GPUs: 4 hours at a time on Free |
:::

- A machine that is **stopped** still pays for its disk at most providers. Delete what you no longer need.
- An idle machine costs the same as a busy one. More in [the lesson on the bill](@gpu-bill).
- Google's price for data out comes from a copy of 24 October 2026. It is for the standard tier, after 200 GiB free each month.
- A public address at AWS costs $0.005 an hour, used or not.

## India, in rupees

::: sortable
| Provider | L4 | L40S | A100 | H100 | H200 | B200 | Price from |
|---|---|---|---|---|---|---|---|
| [IndiaAI portal](https://compute.indiaai.gov.in/indiaaipricecalculator) | ₹44.86 | ₹67.50 | ₹135.90 | ₹153 | ₹140 | ₹290.70 | no date |
| [E2E Networks](https://www.e2enetworks.com/pricing.md) | ₹49 | ₹102 | ₹189 | ₹379.05 | ₹502.55 | ₹759.05 | 30 Dec |
| [E2E Networks, spot](https://www.e2enetworks.com/pricing.md) | - | - | ₹66 | ₹70 | ₹88 | - | 30 Dec |
| [NeevCloud](https://neevcloud.com/pricing.php) | - | - | ₹177.97 | ₹268.31 | ₹322.24 | - | 30 Dec |
| [Yotta Shakti, virtual machine](https://shakticloud.ai/pricing) | - | ₹302 | - | ₹596 | - | - | 30 Dec |
| [Yotta Shakti, whole machine](https://shakticloud.ai/pricing) | - | ₹238 | - | ₹428 | - | ₹473 | 30 Dec |
:::

- **IndiaAI** is a government portal. You need an approval, and there are conditions for students, researchers, startups and small companies. The H100 row is the SXM card (PCIe: ₹252). The page does not say whether tax or subsidy is included. The often quoted ₹65 an hour is a headline figure, not the price of an H100.
- **E2E Networks** adds 18% GST. An H100 at ₹379.05 then costs ₹447.28. Its spot machines can be taken back at any time.
- **NeevCloud** marks A100, H100 and H200 as "on request". It also lists an RTX 5090 from ₹100, an RTX 3090 at ₹72.81 and a T4 at ₹39.10.
- **Yotta** also sells a small slice of an H100, with 10 GB, for ₹30,000 a month.
- **JioCloud** offers H200 machines but shows no price.
- **Global clouds with GPUs in India**: AWS in Mumbai and Hyderabad, Google in Mumbai and Delhi. Lambda lists an Indian region, but which GPUs it has there was not seen.
- Who can apply and how is in [the lesson on India](@providers-india).

## Serverless: pay only while it runs

::: sortable
| Provider | L4 | L40S | A100 | H100 | H200 | B200 | Billed by | Price from |
|---|---|---|---|---|---|---|---|---|
| [Modal](https://modal.com/pricing) | $0.74 calc | $1.99 calc | $2.69 calc | $4.29 calc | $4.99 calc | $7.49 calc | second | 30 Dec |
| [Runpod Serverless](https://docs.runpod.io/serverless/pricing.md) | $0.75 | $1.89 | $2.99 | $5.89 | $6.99 | $12.19 | second | 28 Oct |
| [Baseten](https://www.baseten.co/pricing/) | $1.70 | - | - | $6.50 | - | $9.98 | minute | 31 Dec |
| [Replicate](https://replicate.com/pricing) | - | $3.51 | $5.04 | $5.49 | $5.49 | - | second | 30 Dec |
| [Beam](https://www.beam.cloud/pricing.md) | - | - | - | $3.50 | $3.99 | $5.71 | not read | no date |
| [Google Cloud Run](https://cloud.google.com/run/pricing) | $0.67 calc | - | - | - | - | - | 100 ms | 27 Oct |
:::

- Prices are per hour of running time. Modal, Beam and Cloud Run bill processor and memory on top.
- Modal gives $30 of free compute a month. A machine that may not be interrupted costs three times as much there.
- After the last request, a copy often stays awake for a while and is billed: 60 seconds by default at Modal, 5 seconds at Runpod.
- When this is cheaper than a machine of your own is worked out in [the serverless lesson](@serverless).

## Your own copy of a model, run by them

::: sortable
| Provider | L4 | L40S | A100 | H100 | H200 | B200 | Price from |
|---|---|---|---|---|---|---|---|
| [Hugging Face Endpoints](https://huggingface.co/pricing) | $0.80 | $1.80 | $2.50 | - | $5.00 | - | 30 Dec |
| [Hugging Face Jobs](https://huggingface.co/docs/hub/jobs-pricing) | - | - | $2.50 | - | $5.00 | - | 19 Dec |
| [DeepInfra](https://deepinfra.com/pricing) | - | - | $1.49 | $2.90 | $3.49 | $4.89 | no date |
| [Together, dedicated](https://www.together.ai/pricing) | - | - | - | $5.49 | - | - | 30 Dec |
| [Fireworks, dedicated](https://fireworks.ai/pricing) | - | - | - | $8.00 | - | - | no date |
:::

Hugging Face Endpoints can go to sleep when nobody asks, and need some minutes to wake. Jobs is for training scripts, billed by the minute, and stops after 30 minutes unless you set another limit.

## Model APIs: price of a million tokens

::: sortable
| Model | Provider | Reading | Writing | Price from |
|---|---|---|---|---|
| Qwen3.5 9B | [Together](https://www.together.ai/pricing) | $0.17 | $0.25 | 30 Dec |
| Nemotron 3.5 Lightning 30B | [Fireworks](https://fireworks.ai/pricing) | $0.05 | $0.20 | no date |
| gemma-3-4b-it | [DeepInfra](https://deepinfra.com/pricing) | $0.05 | $0.10 | no date |
| gpt-oss-20b | [Groq](https://console.groq.com/docs/models) | $0.17 | $0.36 | 30 Dec |
| gpt-oss-120b | [Baseten](https://www.baseten.co/pricing/) | $0.10 | $0.50 | 31 Dec |
| gpt-oss-120b | [Fireworks](https://fireworks.ai/pricing) | $0.15 | $0.60 | no date |
| gpt-oss-120b | [Groq](https://console.groq.com/docs/models) | $0.33 | $0.71 | 30 Dec |
| GLM-5.3 | [DeepInfra](https://deepinfra.com/pricing) | $0.56 | $2.50 | no date |
| GLM-5.3 | [Together](https://www.together.ai/pricing) | $1.26 | $3.96 | 30 Dec |
| GLM-5.3 | [Fireworks](https://fireworks.ai/pricing) | $1.40 | $4.40 | no date |
| GLM-5.3 | [Baseten](https://www.baseten.co/pricing/) | $1.40 | $4.40 | 31 Dec |
:::

- The same open model can cost more than twice as much at another provider. A lower price can come with a smaller number format or a slower answer, and the pages did not say. Test before you choose.
- Text that was read before is often cheaper. Fireworks charges $0.26 instead of $1.40 for cached reading of GLM 5.3.
- OpenRouter gives one key for many providers. It adds nothing to the token price, and 5.5% when you buy credit.
- API, rented GPU or your own? [Do the sum](@api-rent-own), or use [the calculator](@calculators).

## Managed fine-tuning

::: sortable
| Service | Model | A million training tokens | Also | Price from |
|---|---|---|---|---|
| [Together](https://www.together.ai/pricing) | Qwen3.5 9B | $0.34 | at least $4 a job | 30 Dec |
| [Together](https://www.together.ai/pricing) | Llama 3.3 70B | $2.03 | at least $4 a job | 30 Dec |
| [Together](https://www.together.ai/pricing) | gpt-oss-120B | $2.50 | at least $6 a job | 30 Dec |
| [Together](https://www.together.ai/pricing) | GLM-5.3 | $40.00 | at least $60 a job | 30 Dec |
| [Tinker](https://thinkingmachines.ai/tinker/pricing/) | Qwen3.5-4B | $0.74 | reading and writing billed apart | 19 Oct |
| [Tinker](https://thinkingmachines.ai/tinker/pricing/) | Qwen3.5-9B | $1.46 | reading and writing billed apart | 19 Oct |
| [Tinker](https://thinkingmachines.ai/tinker/pricing/) | Qwen3.8-27B | $4.10 | reading and writing billed apart | 19 Oct |
| [Fireworks](https://fireworks.ai/pricing) | Qwen 3.6 35B A3B | $2.14 | or from $8.00 a GPU-hour | no date |
| [Fireworks](https://fireworks.ai/pricing) | GLM 5.3 Flash | $8.89 | or from $8.00 a GPU-hour | no date |
| [Fireworks](https://fireworks.ai/pricing) | Kimi K3 | $32.55 | or from $8.00 a GPU-hour | no date |
| [Baseten Loops](https://www.baseten.co/pricing/) | Qwen4-35B-A3B | $0.65 | reading and writing billed apart | 31 Dec |
| [AWS Bedrock](https://aws.amazon.com/bedrock/pricing/) | Llama 2 13B | $1.49 | then $23.50 an hour to serve it | 31 Dec |
:::

- For a small dataset the **minimum** is the real price. A million tokens for Qwen3.5 9B at Together cost $0.34 by the rate, and you pay $4.
- DPO at Together costs 2.5 times as much as training on examples.
- Training is often the small part. Look at what it costs to serve the result, as in the last row.
- Google's tuning of open models exists, but its price was not found.

## Free places to learn

| Place | What you get | Limit |
|---|---|---|
| [Google Colab](https://research.google.com/colaboratory/faq.html) | a GPU or TPU when one is free | at most 12 hours a session, other limits not published |
| [Kaggle](https://www.kaggle.com/docs/efficient-gpu-usage.md) | a GPU | 30 hours a week, stops after 60 idle minutes |
| [Modal Starter](https://modal.com/pricing) | $30 of compute each month | about 40 hours of an L4, calc |
| [Lightning AI](https://lightning.ai/pricing) | one free processor studio | restart every 4 hours |
| [Hugging Face ZeroGPU](https://huggingface.co/pricing) | a shared GPU for demos | a quota |
| [Tinker](https://thinkingmachines.ai/tinker/pricing/) | training of one model, Inkling 2 Mini, for $0 | rate limits |

## What could not be read

- AWS: prices on demand and spot for its GPU machines, and its price for data out.
- Microsoft Azure: all GPU prices, and which GPUs it has in India. It sells A100, H100 and AMD MI300X.
- Oracle Cloud: all GPU prices. It sells most NVIDIA types and AMD MI300X and MI355X.
- Google: prices for Mumbai and Delhi, and for B200.
- Vast.ai, Prime Intellect and SF Compute: live prices. Vast.ai and SF Compute are markets, so the price changes all the time.
- Google Colab's paid plans, and JioCloud.

The rows of October 2026 (Google, Runpod Serverless and Tinker) are the oldest. Check those first.
