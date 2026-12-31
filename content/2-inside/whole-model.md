---
title: The whole model in forty lines
lead: "All parts are on the table. You put them together, load Minnow's weights, and check the result against the original and against Hugging Face's own Llama code."
docs: "Llama in the transformers library | https://github.com/huggingface/transformers/blob/main/src/transformers/models/llama/modeling_llama.py; Attention Is All You Need | https://arxiv.org/abs/1706.03762"
---
::: strip
```fig h=330 alt="A map of Minnow from bottom to top: embedding table, four blocks each with attention and feed-forward, a last norm, and the embedding table again for the scores."
t(150, 324, 'token ids', {c:'sand', size:14}); box(60, 280, 180, 26, 'embedding table', {fill:'neg', size:14});
range(4).forEach(i => { const y = 236 - i * 46; box(60, y, 86, 36, 'attention', {fill:'card', size:14}); box(154, y, 86, 36, 'feed-fwd', {fill:'card', size:14}); t(50, y + 23, String(i + 1), {a:'end', c:'soft', size:14, mono:true}); });
brace(248, 98, 272, '4 blocks,\nall alike'); box(60, 64, 180, 24, 'last norm', {size:14}); box(60, 30, 180, 26, 'embedding table', {fill:'neg', size:14}); t(150, 20, '512 scores', {c:'pos', size:14});
t(256, 298, 'the same\ntable, twice', {a:'start', size:13.5, c:'soft'});
```
The whole of Minnow. A larger model of the Llama family has the same map, only taller and wider.

```fig h=330 alt="The shape of the data on its way: 9 ids, a table of 9 by 64, the same shape after every block, then 9 by 512 scores."
t(180, 24, 'shapes on the way', {b:true});
[['the ids', '9', 14, 'sand'], ['after the table', '9 x 64', 100, 'neg'], ['after 1 block', '9 x 64', 100, 'neg'], ['after 4 blocks', '9 x 64', 100, 'neg'], ['the scores', '9 x 512', 180, 'pos']].forEach(([l, s, w9, c], i) => { const y = 46 + i * 56; t(122, y + 24, l, {a:'end', size:14}); box(136, y, w9, 38, '', {fill:c}); t(136 + w9 + (w9 > 150 ? -10 : 10), y + 24, s, {a:w9 > 150 ? 'end' : 'start', mono:true, size:15, c:w9 > 150 ? 'on' : 'ink', free:true}); });
```
The shape never changes between the first block and the last. That is why blocks can be stacked as high as you like.
:::

## The parts and where you met them

| Part | Name in the file | What it does |
|---|---|---|
| [Embedding](@embeddings) | `embed_tokens` | id to a row of 64 numbers |
| [Norm](@norm-residual) | `input_layernorm`, `post_attention_layernorm`, `norm` | bring to a normal size |
| [Query, key, value](@queries-keys) | `q_proj`, `k_proj`, `v_proj` | ask, be found, hand over |
| [Output of the heads](@many-heads) | `o_proj` | mix the heads |
| [Feed-forward](@feed-forward) | `gate_proj`, `up_proj`, `down_proj` | work on each token alone |

These names are the same in Minnow, in Llama, in Qwen3 and in many others. If you can read this table, you can read their files.

## Write it

No classes, no library for models. Only the weights from the file, matrix products, and the order of the steps. Type it by hand, it is worth it.

```python run type file=mine.py
import torch
from safetensors.torch import load_file

W = load_file("minnow-base/model.safetensors")
HEADS, SHARED, SIZE, BLOCKS = 4, 2, 16, 4

def norm(x, name):
    return W[name] * x / (x.pow(2).mean(-1, keepdim=True) + 1e-5).sqrt()

def turn(x):                                          # x: heads, tokens, size
    T = x.shape[1]
    speed = 10000.0 ** (-torch.arange(0, SIZE, 2) / SIZE)
    angle = torch.arange(T)[:, None] * speed
    cos, sin = angle.cos().repeat(1, 2), angle.sin().repeat(1, 2)
    a, b = x.chunk(2, dim=-1)
    return x * cos + torch.cat([-b, a], -1) * sin

def attention(x, p):
    T = len(x)
    q, k, v = [(x @ W[f"{p}.{n}_proj.weight"].T).view(T, -1, SIZE).transpose(0, 1)
               for n in "qkv"]
    q, k = turn(q), turn(k)
    k = k.repeat_interleave(HEADS // SHARED, 0)       # two heads, one set
    v = v.repeat_interleave(HEADS // SHARED, 0)
    score = q @ k.transpose(1, 2) / SIZE ** 0.5
    future = torch.ones(T, T, dtype=torch.bool).triu(1)
    share = score.masked_fill(future, float("-inf")).softmax(-1)
    return (share @ v).transpose(0, 1).reshape(T, -1) @ W[f"{p}.o_proj.weight"].T

def feed_forward(x, p):
    gate = torch.nn.functional.silu(x @ W[f"{p}.gate_proj.weight"].T)
    return (gate * (x @ W[f"{p}.up_proj.weight"].T)) @ W[f"{p}.down_proj.weight"].T

def model(ids):
    table = W["model.embed_tokens.weight"]
    x = table[ids]
    for i in range(BLOCKS):
        p = f"model.layers.{i}"
        x = x + attention(norm(x, f"{p}.input_layernorm.weight"), f"{p}.self_attn")
        x = x + feed_forward(norm(x, f"{p}.post_attention_layernorm.weight"),
                             f"{p}.mlp")
    return norm(x, "model.norm.weight") @ table.T

if __name__ == "__main__":
    print(model([5, 6, 7]).shape)
```

The last line of `model` is a small surprise. The scores are the dot products of the finished row with **every row of the embedding table**. The table that turned ids into numbers now turns numbers back into a choice. This is called **tied embeddings**. Many larger models have a second table for it instead (`lm_head`).

## Is it right?

Text that looks good proves little. Compare numbers.

```python run with=mine.py
import torch
from mine import model
from minnow import load, tokenizer

tok = tokenizer()
ids = tok.encode("Asha was hungry. Ravi gave Asha some").ids
a = model(ids)
with torch.no_grad():
    b = load()(torch.tensor([ids]))[0]
print("shape:", tuple(a.shape))
print("largest score:", round(b.abs().max().item(), 2))
print(f"largest difference: {(a - b).abs().max().item():.6f}")

for _ in range(20):
    ids.append(int(model(ids)[-1].argmax()))
print(tok.decode(ids))
```

The tiny difference that is left comes from rounding: the same sums in another order. Now the harder test. The folder `minnow-base` has the names and settings of a Llama model, so the transformers library opens it with its own Llama code, written by other people.

```python run stderr with=mine.py
import torch
from mine import model
from minnow import tokenizer
from transformers import LlamaForCausalLM

other = LlamaForCausalLM.from_pretrained("minnow-base")
ids = tokenizer().encode("One evening, Tara went to the old bridge.").ids
with torch.no_grad():
    b = other(torch.tensor([ids])).logits[0]
print(type(other).__name__, f"{other.num_parameters():,} weights")
print("same scores:", torch.allclose(model(ids), b, atol=1e-3))
```

::: idea A model is a file and a page of code
The code is public, short, and nearly the same for whole families. What cost the money is the file: the numbers that training found. This is why "open weights" is worth so much, and why the course has that name.
:::

::: trap Right shape, wrong model
Most mistakes in a rebuilt model don't stop the program. Turn the queries but forget the keys, or swap the two halves of a pair, and all shapes still fit. The text only gets worse. So test against a known model, and when the numbers differ, compare after each block to find the first place where they part.
:::

::: exercise Break it on purpose
Make three mistakes, one at a time: no division by the root, turning the wrong way round, and queries turned but not the keys. For each, look at the guess after "Zoya is a" and at the average chance of the right next token over 20 stories. What does the single guess tell you?
---
```python run with=mine.py
import torch
from corpus import stories
from minnow import tokenizer

tok, source = tokenizer(), open("mine.py").read()
texts = [[0] + tok.encode(s).ids for s in stories(20, 99)]
mistakes = {"none": ("", ""),
            "no division": (" / SIZE ** 0.5", ""),
            "turned backwards": ("[-b, a]", "[b, -a]"),
            "keys not turned": ("turn(q), turn(k)", "turn(q), k")}

for name, (old, new) in mistakes.items():
    code = {"__name__": "test"}
    exec(source.replace(old, new) if old else source, code)
    p = code["model"](tok.encode("Zoya is a").ids)[-1]
    total = n = 0
    for ids in texts:
        c = code["model"](ids)[:-1].softmax(-1)
        total += c.gather(-1, torch.tensor(ids[1:])[:, None]).sum().item()
        n += len(ids) - 1
    print(f"{name:16} {tok.decode([int(p.argmax())])!r}  {total / n:.2f}")
```
Nothing at all. All four versions say " do" for doctor. The average over 20 stories shows the damage: a little without the division, a lot when the positions are wrong. One good answer never proves that a model is built correctly.
:::

::: quiz What differs between block 1 and block 4 of Minnow?
- [ ] The order of the steps inside
- [x] Only the numbers in their tables
- [ ] The shape of what they return
---
All blocks run the same code and keep the shape. Different weights make them do different work. This is why the number of blocks is one line in the settings.
:::

::: recap
- A model of this family is: a table, N equal blocks, a norm, a table.
- A block is: add attention, then add feed-forward, each after a norm.
- The code fits on a page. The weights are the model.
- Prove a rebuilt model by comparing scores with the original.
:::
