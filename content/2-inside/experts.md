---
title: Many experts, few at work
lead: "A model can own 117 billion weights and use only 5 billion for each token. You build such a layer in 25 lines and learn what it costs in memory and speed."
docs: "Mixtral of Experts | https://arxiv.org/abs/2401.04088; Switch Transformers | https://arxiv.org/abs/2101.03961"
---
::: strip
```fig h=280 alt="A token meets a router, which wakes two of sixteen small networks. The others stay asleep."
tokens(20, 116, [' cake'], {hl:[0], size:16}); arrow([92, 132], [112, 132], {}); box(114, 108, 70, 48, 'router', {fill:'sand'});
range(16).forEach(i => { const x = 222 + (i % 4) * 32, y = 64 + Math.floor(i / 4) * 36, on = i === 4 || i === 12; box(x, y, 26, 30, '', {fill:on ? 'pos' : 'card', c:on ? 'n' : 'soft'}); if (on) arrow([186, 132], [x - 2, y + 15], {c:'pos'}); });
t(283, 40, '16 experts', {b:true}); t(283, 232, '2 awake', {c:'pos'}); t(180, 264, 'all of them need memory', {c:'soft', size:14});
```
For each token a router picks a few small networks. The rest do nothing, but they must be there.

```fig h=280 alt="Total and active weights: gpt-oss-120b 117 billion, 5.1 active. sarvam-105b 105, 10.3. DeepSeek-V3 671, 37."
t(180, 26, 'billions of weights', {b:true});
[['gpt-oss-120b', 117, 5.1], ['sarvam-105b', 105, 10.3], ['DeepSeek-V3', 671, 37]].forEach(([n, a, b], i) => { const y = 58 + i * 72, u = 250 / 671; t(16, y, n, {a:'start', size:14.5}); box(16, y + 8, a * u, 14, '', {fill:'neg', r:3}); box(16, y + 26, b * u, 14, '', {fill:'pos', r:3}); t(24 + a * u, y + 20, a + ' in all', {a:'start', size:13.5, c:'neg'}); t(24 + b * u, y + 38, b + ' per token', {a:'start', size:13.5, c:'pos'}); });
```
Cold: what must lie in memory. Warm: what each token uses.
:::

## Pay for memory, not for work

[Feed-forward layers](@feed-forward) hold most of a model's weights and much of what it knows. A model with more of them can know more, but every token has to pass through all of them, and that takes time.

But does a token about cake need the weights that know about Java? A **mixture of experts** (MoE) says no. It replaces the one large feed-forward layer of a block with many small ones, the **experts**. A small table, the **router**, gives each expert a score for this token. The best few run, and their results are mixed by their shares. The attention stays as it was.

## A layer of eight experts

```python run type hl=14-16
import torch
import torch.nn as nn
from minnow import MLP, load, tokenizer
from types import SimpleNamespace

class Experts(nn.Module):
    def __init__(self, width=64, inner=44, n=8, use=2):
        super().__init__()
        c = SimpleNamespace(hidden_size=width, intermediate_size=inner)
        self.router = nn.Linear(width, n, bias=False)
        self.experts, self.use = nn.ModuleList(MLP(c) for _ in range(n)), use

    def forward(self, x):                        # x: (tokens, width)
        score, chosen = self.router(x).topk(self.use, dim=-1)
        share, out = score.softmax(-1), torch.zeros_like(x)
        for e, expert in enumerate(self.experts):
            row, place = (chosen == e).nonzero(as_tuple=True)
            if len(row):                         # nobody chose it: no work
                out[row] += share[row, place, None] * expert(x[row])
        return out, chosen

torch.manual_seed(0)
layer, m, tok = Experts(), load(), tokenizer()
ids = tok.encode("Asha gave Ravi some rice. Ravi ate rice.").ids
out, chosen = layer(m.model.embed_tokens(torch.tensor(ids)))
for i, c in zip(ids, chosen.tolist()):
    print(f"{tok.decode([i]).strip():5} experts {sorted(c)}")
own = sum(p.numel() for p in layer.parameters())
one = sum(p.numel() for p in layer.experts[0].parameters())
print(f"owns {own:,} weights, uses {2 * one + 64 * 8:,} per token")
```

Compare it with the feed-forward layer of Minnow, which has 33,792 weights and uses all of them. The new layer owns twice as many and uses half as many.

This router is random, so its choices mean nothing yet. Still, the same token goes to the same experts both times: look at "ri", "c" and "e". That is because the layer reads the bare embeddings here. In a real block the router reads the row after attention, so the words before a token can change the choice. In a trained model the router learns along with the rest. Experts then specialise, though rarely in ways we would name "the cooking expert".

One thing here is different from all layers before. The path is chosen for each **token**, not once for the whole text. Two tokens of the same sentence can go to different experts.

## Reading a name like 35B-A3B

The name says: 35 billion weights in total, 3 billion **active** for each token. Two numbers, two different bills.

- **Memory** follows the total. Any expert can be chosen for the next token, so all must be loaded.
- **Work per token** follows the active part. At best, it writes about as fast as a dense model of 3 billion.

"Dense" is the word for a model without experts, in which every token uses every weight.

```python run
for name, total, active in (("Qwen4-35B-A3B, network only", 35, 3),
                            ("a dense model of 35B", 35, 35)):
    print(f"{name:28} memory {total * 2:3} GB,"
          f" read per token {active * 2:3} GB")
```

Both need 70 GB with 2 bytes per weight. But for each new token the first one reads 6 GB and the second 70 GB. Since writing speed depends mostly on how fast weights can be read ([The speed limit](@speed-limit)), the difference is large.

Where do the 5.1 billion of gpt-oss-120b come from? Its settings name 36 blocks with 128 experts each, and 4 per token. That is enough to check.

```python run
width, inner, blocks, experts, used = 2880, 2880, 36, 128, 4
heads, sets, size = 64, 8, 64
attention = 2 * width * size * (heads + sets) * blocks
one = 3 * width * inner * blocks               # one expert in each block
print(f"all experts {experts * one / 1e9:.1f} billion")
scores = 201088 * width                        # the table for the scores
print(f"active: {(used * one + attention + scores) / 1e9:.1f} billion")
```

::: trap "120B, so I need a huge cluster" and "5B active, so it runs on my laptop"
Both are wrong. The memory bill is for all 117 billion weights. This model is stored in about 4 bits each and takes 65 GB, so OpenAI's card says it fits on one GPU of 80 GB. A laptop with 16 GB can't hold it, however few weights are active. Count the total for memory and the active part for speed.
:::

::: deep What is hard about training experts
If the router starts to like one expert, that one gets all the practice, becomes better and is chosen even more. The others never learn. Makers therefore push towards an even use, for example with a small penalty. And in a large cluster the experts sit on different GPUs, so tokens must travel to them. You meet that in [Training on many GPUs](@many-gpu-training).
:::

::: exercise Which is faster, which is smaller?
Model A is dense with 27B weights. Model B is a mixture, 119B with 6.5B active. Both use one byte per weight. Which needs more memory, which reads less per token, and by what factor?
---
A needs 27 GB, B needs 119 GB, 4.4 times as much. Per token A reads 27 GB and B 6.5 GB, 4.2 times less. On a machine where both fit, B writes faster. If your machine has 32 GB, only A is a choice.

These are the sizes of Qwen3.8-27B and Mistral Small 4.
:::

::: quiz A mixture has 128 experts per block and uses 4. How many of them must be in memory?
- [ ] 4, the active ones
- [ ] 32, a quarter
- [x] 128, all of them
---
The choice is made anew for each token and each block. Loading an expert only when it is needed would be far too slow, unless it lies in memory that is nearly as fast.
:::

::: recap
- A mixture of experts replaces the feed-forward layer by many small ones and a router.
- Each token uses a few of them.
- Total weights decide the memory, active weights decide the speed.
- 35B-A3B means 35 billion in all, 3 billion per token.
:::
