---
title: "Project: a large model for 500 people"
lead: "A complete plan for one very large open-weight model in a company of 500: the crowd in numbers, the model, the GPUs, the command, the bill, and the honest question whether to do it at all."
docs: vLLM recipe for DeepSeek V4.1 Flash | https://raw.githubusercontent.com/vllm-project/recipes/main/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml; DeepSeek V4.1 Flash 1214 | https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214; DeepSeek API prices | https://api-docs.deepseek.com/quick_start/pricing
---
::: strip
```fig h=272 alt="A server with eight GPUs, four for each of two copies of the model, and normal memory below that holds a lookup table for each copy."
t(180, 24, 'one server, 8 x H200, two copies', {b:true});
[0, 1].forEach(k => { const x = 14 + k * 170; box(x, 40, 160, 214, '', {fill:'n'}); range(4, i => { const X = x + 9 + (i % 2) * 73, Y = 50 + Math.floor(i / 2) * 58; path(`M${X} ${Y}h69v50h-69z`, {fill:'card', c:'soft'}); path(`M${X} ${Y}h${(69 * 87.2 / 141).toFixed(1)}v50h-${(69 * 87.2 / 141).toFixed(1)}z`, {fill:'neg'}); path(`M${X + 42.7} ${Y}h20.2v50h-20.2z`, {fill:'pos'}); }); box(x + 9, 172, 142, 42, 'lookup table', {fill:'sand', sub:'in normal memory', size:14}); t(x + 80, 240, 'copy ' + (k + 1), {size:14}); });
```
To scale: the cold part of each GPU holds weights, the warm part is room for the cache. A large table waits outside in normal memory.

```fig h=272 alt="Bars for the monthly cost: API about 1,400 dollars, office hours 9,504, always on 31,536."
t(180, 28, 'dollars for one month', {b:true});
bars(8, 56, [['API', 1410, 'neg'], ['office hours', 9504, 'pos'], ['always on', 31536, 'pos']], {w:178, lw:104, rh:52, fmt:v => Math.round(v).toLocaleString('en-US')});
t(180, 236, 'the same model, the same questions', {size:14, c:'hot'}); t(180, 258, 'your own server is not the cheap way', {size:14, c:'soft'});
```
The sum that decides. It comes at the end of this page, and in a real project it should come first.
:::

## 1. The crowd in numbers

Five numbers are guesses about your people. Write them down, because everything follows from them. Replace them with real ones as soon as you have a trial.

```python run type
people, each_day, hours, peak = 500, 40, 8, 3        # peak: 3 times the average
read, write, pace = 20_000, 1_500, 30                # tokens in, out, out per second

rate = people * each_day / (hours * 3600) * peak
seats = rate * write / pace
print(f"{rate:.2f} questions a second at the peak, {seats:.0f} answers at the same time")
print(f"cache for {seats * read / 1e6:.1f} million tokens")
print(f"writes {seats * pace:,.0f} tokens a second, reads {rate * read:,.0f}")
```

You did this sum in [Find the point where it breaks](@load-test). Long prompts (documents, code, chat history) make the reading so large.

## 2. The model

First try something smaller. Only if your own test says that the small ones fail, compare the large ones.

| Model | Weights, active for a token | Licence | On disk |
|---|---|---|---|
| [gpt-oss-120b](https://huggingface.co/openai/gpt-oss-120b) | 117B, 5.1B | Apache 2.0 | 65 GB |
| [Sarvam 105B](https://huggingface.co/sarvamai/sarvam-105b), 22 Indian languages | 105B, 10.3B | Apache 2.0 | 424 GB |
| [DeepSeek V4.1 Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | 552B + 196B table, 8B to read, 16B to write | MIT | about 510 GB |
| [Kimi K3.1 Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro) | 2.8T, 104B | own licence | 1.56 TB |

This plan takes DeepSeek V4.1 Flash. The [licence](@licences) is plain MIT, the file fits one server, and vLLM publishes a tested recipe for eleven types of machine. All facts were read on 31 December 2026.

## 3. The GPUs

The recipe gives a real measurement for H200, which is better than any formula. Four GPUs hold one copy. The lookup table (Engram, 183 GiB) stays in the normal memory of the server.

```python run
gib = 2 ** 30
weights, cache, tokens = 81.2 * gib, 38.5 * gib, 20e6        # from the recipe, 4 x H200
print(f"each GPU: {weights / 1e9:.0f} GB weights + {cache / 1e9:.0f} GB cache of 141 GB")
print(f"cache for each token: {4 * cache / tokens / 1000:.1f} KB")
print(f"52 people on this copy may hold {tokens / 52:,.0f} tokens each")

step = 4 * weights / (4 * 4.8e12)                  # every weight read once, H200 speed
print(f"at best {1 / step:.0f} tokens a second for each person")

sums = 2 * 8e9 * 41_667                            # 8B weights work on each token read
print(f"reading: {sums / 1e15:.2f} of {8 * 1.98:.1f} PF that 8 GPUs have in FP8")
```

Memory is no problem: we need 20,000 tokens for each person and have room for almost 400,000. Speed is tighter. If 52 people together touch every expert, a step reads all weights once, and the [speed limit](@speed-limit) is 55 tokens a second. We need 30, and real servers stay well below the limit. Reading needs little of the calculating power, even if nothing is cached. So the plan is **two copies on one server with 8 x H200**, and the load test decides about more.

::: trap The formula that was ten times wrong
Put the config of this model (40 blocks, 1 key head of 512 numbers, 16-bit) into the usual cache formula, and you get 82 KB for each token. The measurement says about 8 KB, and the maker states 890 bytes for the compressed part. This model keeps only a part of its past. For a new kind of attention, trust the line `GPU KV cache size` in the log and nothing else.
:::

## 4. The command

```sh plain gpu
$ CUDA_VISIBLE_DEVICES=0,1,2,3 vllm serve deepseek-ai/DeepSeek-V4.1-Flash-1017 \
    --tensor-parallel-size 4 --tokenizer-mode deepseek_v41 \
    --engram-config '{"cpu_offload":true}' --reasoning-parser deepseek_v41 \
    --language-model-only --port 8001
# the second copy: GPUs 4,5,6,7 and port 8002; a router stands in front
```

The recipe names the version of 17 October (1017). Its measurements were made with the first version, of 9 September, which has the same shape and size. A newer one, 1214, is out. Begin with the version in the recipe, then move to the new one through [your gate](@update-safely). `--language-model-only` leaves out the part for pictures and frees memory.

## 5. The bill

```python run
hours = {"always on": 730, "office hours": 220}
for name, price in [("Hyperstack", 5.00), ("Nebius", 5.40)]:
    print(f"{name:14}", *[f"{k} ${8 * price * h:9,.0f}" for k, h in hours.items()])
print(f"{'AWS Mumbai':14} always on ${8 * 6.866 * 730:9,.0f}")
for name, price, tax in [("NeevCloud", 322.24, 1.18), ("E2E", 502.55, 1.18)]:
    print(f"{name:14}", *[f"{k} ₹{8 * price * h * tax:9,.0f}" for k, h in hours.items()])

asked = 500 * 40 * 22                                    # one month of working days
into, out = asked * 20_000 / 1e6, asked * 1_500 / 1e6    # million tokens
half = lambda low, high: (low + high) / 2                # half of the day is peak time
known = 0.6                                              # share that is already cached
api = into * ((1 - known) * half(.15, .30) + known * half(.003, .006)) + out * half(.6, 1.2)
print(f"API, same model: {into:,.0f} million in, {out:,.0f} million out: ${api:,.0f}")
```

Prices for one H200 for one hour: [Hyperstack](https://www.hyperstack.cloud/gpu-pricing), [Nebius](https://nebius.com/prices), [AWS Capacity Blocks](https://aws.amazon.com/ec2/capacityblocks/pricing/), [NeevCloud](https://neevcloud.com/pricing.php) (ask first whether machines are free), [E2E](https://www.e2enetworks.com/pricing.md). The two Indian lists are without tax, so 18% GST is added here. The API is DeepSeek's own. It is cheaper outside its peak hours, which are 6:30 to 9:30 and 11:30 to 15:30 in India, Monday to Friday. That 60% of the input is cached is our guess. AWS rents these machines for whole days, not for office hours. If you rent by the hour, delete the server each evening and keep the file on a disk. Disks, network and the people who look after the server are not in this sum.

The result is clear. A server that is always on costs more than twenty times as much, and in office hours still almost seven times. More people hardly change that, because then you need more servers. The licence lets other companies offer the same weights too, so compare their prices and ask each one where your text goes.

::: idea So why would anyone do it?
Because the text may not leave the company or the country. Because you changed the weights yourself. Because a provider can change or stop a model, and your file stays. If none of these is true, use an API and spend the money on your data and your test. An open-weight model leaves you both ways.
:::

## 6. The plan, and what can go wrong

::: steps Eight weeks
```fig w=560 h=150 alt="Weeks 1 and 2: test through the API."
time(10, 20, 530, [['test', [[0,2,'pos','API only']]], ['server', []], ['people', []]], {lw:80, rh:32, end:8, axis:'8 weeks'});
```
**Weeks 1 and 2.** 100 of your own questions, through an API, with harmless text. Three models, blind. No GPU yet.

```fig w=560 h=150 alt="Weeks 3 and 4: rent the server, measure speed and load."
time(10, 20, 530, [['test', [[0,2,'pos','API only']]], ['server', [[2,4,'neg','measure']]], ['people', []]], {lw:80, rh:32, end:8, axis:'8 weeks'});
```
**Weeks 3 and 4.** Rent the server by the hour for some days. Read the cache line, find the knee, check the bill, delete it.

```fig w=560 h=150 alt="Weeks 5 to 8: 25 people first, then all."
time(10, 20, 530, [['test', [[0,2,'pos','API only']]], ['server', [[2,4,'neg','measure'],[4,8,'neg','run']]], ['people', [[4,6,'sand','25'],[6,8,'sand','500']]]], {lw:80, rh:32, end:8, axis:'8 weeks'});
```
**Weeks 5 to 8.** 25 people, then all. The numbers of the 25 replace the guesses of step 1.
:::

| Risk | Sign | Answer |
|---|---|---|
| The server fails | no answers | the same model by API for harmless text, or a second server at double the price |
| Thinking is on by default in this recipe | answers have, for example, 5,000 tokens, not 1,500 | set `reasoning_effort`, [count again](@thinking-models) |
| 30 tokens a second are not reached | the load test says so | more copies, or lower the promise |
| Text leaks through logs | full prompts on the disk | [short logs, private network](@safe-serving) |
| Nobody looks after it | the first bad weekend | name two people before you rent |

::: exercise Would the smaller model do?
Suppose gpt-oss-120b passes your test. It has 36 blocks, 8 key heads of 64 numbers, a file of 65.3 GB. How many people with 20,000 tokens fit beside it on one H100 (80 GB), H200 (141 GB) and B200 (180 GB), and what do 104 people cost each month at Nebius?
---
```python run
import math
token = 36 * 2 * 8 * 64 * 2                              # bytes, if every block keeps all
for name, gb, price in (("H100", 80, 4.50), ("H200", 141, 5.40), ("B200", 180, 8.50)):
    people = int((gb * 0.92 - 65.3) * 1e9 / (20_000 * token))
    gpus = math.ceil(104 / people)
    print(f"{name}: {people:2} people on a GPU, so {gpus:2} GPUs, ${gpus * price * 730:,.0f} a month")
```
The weights fit an H100, but almost no cache does. Three H200 have the room for about a third of the price of the large plan. Their speed is again a question for the load test. That is why step 2 begins with "first try something smaller".
:::

::: quiz The company has 500 people, normal office text, no strict rules on where it goes, and a good test shows that this model is right for it. What does the plan say?
- [ ] Buy eight H200, because 500 people is a lot
- [x] Use the model through an API, keep the test, and check the sum again each half year
- [ ] Rent two servers, so that one can fail
---
Without a reason to keep the text or the weights at home, the API wins by far. The work was not wasted: the test and the numbers are what you need to choose, and to change your mind later.
:::

::: recap
- People, questions, tokens, pace: five guesses give seats, cache and speed.
- A published measurement beats a formula. Your own log beats both.
- Here two copies of four GPUs are better than one copy of eight: one can be changed while the other works.
- Do the bill before the server. Know your reason if the API is cheaper.
:::
