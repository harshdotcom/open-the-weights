---
title: The sum before you rent
lead: "Weights, cache, working room: three numbers tell you if a model fits on a GPU and how many people can use it at once. Do it once with a pencil, then let the calculator do it."
docs: Mastering LLM Techniques, Inference Optimization | https://developer.nvidia.com/blog/mastering-llm-techniques-inference-optimization/; vLLM parallelism and scaling | https://docs.vllm.ai/en/stable/serving/parallelism_scaling/
---
::: strip
```fig h=270 alt="A 24 GB GPU filled with 16.4 GB of weights, 1.3 GB of working room and five caches of 1.2 GB each."
t(180, 26, 'Qwen3-8B, 16-bit, on 24 GB', {b:true});
const u = 180 / 24; path('M70 48h90v180h-90z', {c:'soft'}); let y = 228;
const p = (g, c, l) => { const h = g * u; path(`M74 ${y - h + 1}h82v${h - 1.5}h-82z`, {fill:c}); if (l) { t(172, y - h / 2 + 5, l, {a:'start', size:14}); } y -= h; };
p(16.4, 'neg', 'weights, 16.4 GB'); p(1.31, 'sand', 'working room, 1.3'); for (let i = 0; i < 5; i++) p(1.208, 'pos', i === 2 ? '5 people, 6.0' : '');
t(115, 252, '24 GB', {mono:true, size:14, c:'soft'});
```
One GPU as a glass. The weights fill most of it. What is left on top decides how many people can talk at the same time.

```fig h=270 alt="Bars: bytes per weight. 16-bit 2, 8-bit 1, 4-bit file about 0.56."
t(180, 26, 'GB for each billion weights', {b:true}); bars(20, 52, [['16-bit', 2, 'neg'], ['8-bit', 1, 'neg'], ['4-bit file', .5625, 'neg']], {w:170, lw:88, rh:46, fmt:v => v === .5625 ? '0.56' : v.toFixed(0)});
t(180, 224, 'an 8B model: 16, 8 or 4.5 GB', {size:14, c:'soft'}); t(180, 246, 'a 70B model: 140, 70 or 39 GB', {size:14, c:'soft'});
```
Learn these three numbers by heart. They answer most questions before you open a calculator.
:::

## Three parts

1. **Weights** = number of weights × bytes for each weight. This part is fixed.
2. **Cache** = [bytes for one token](@cache-size) × tokens that each person holds × people at the same moment. This part grows while they talk.
3. **Working room** for the numbers inside a step and for the program itself. We take 8% of the weights, but at least 1 GB. That is a rule of thumb, not a maker's figure.

GB always means a billion bytes here.

::: hand Qwen3-8B on a 24 GB card
The model has 8.2 billion weights in 16-bit. Its [config](@read-config) says 36 layers, 8 shared heads and 128 numbers in a head. How many people can each hold 8,192 tokens?
---
Weights: 8.2 × 2 = 16.4 GB.

Working room: 8% of 16.4 = 1.3 GB.

Cache for one token: 36 layers × 2 (key and value) × 8 heads × 128 numbers × 2 bytes = 147,456 bytes. For 8,192 tokens: 1.21 GB for one person.

Left: 24 − 16.4 − 1.3 = 6.3 GB, and 6.3 ÷ 1.21 = 5.2. So **five people**.
:::

## The same sum for larger models

```python run type hl=2-5
def plan(weights, bits, cache_kb, gpu, tokens=8192):
    w = weights * bits / 8                       # GB
    room = max(1, 0.08 * w)
    one = cache_kb * 1024 * tokens / 1e9         # GB for one person
    people = int((gpu - w - room) // one)
    print(f"{w:6.1f} + {room:4.1f} GB on {gpu:3} GB, {one:.2f} GB a person:",
          f"{people} people" if people > 0 else "does not work")

print("8B, 16-bit");   plan(8.2, 16, 144, 24)
print("8B, 4-bit file"); plan(8.2, 4.5, 144, 24)
print("70B, 16-bit");  plan(70, 16, 320, 141)
print("70B, 8-bit");   plan(70, 8, 320, 96); plan(70, 8, 320, 141)
print("gpt-oss-120b, about 4.5 bits"); plan(117, 4.46, 72, 80)
```

Read the results slowly, since they hold three lessons.

- **Fewer bits make room for people.** The 8B model serves 5 people in 16-bit and 15 as a 4-bit file, on the same card.
- **"It fits" is not enough.** A 70B model in 16-bit has 140 GB of weights, and an H200 has 141. The weights go in, and nobody can talk to it.
- **The architecture matters.** gpt-oss-120b has more weights than the 70B model, but a small cache for each token.

The 70B line stands for a typical dense model with 80 layers and 8 shared heads. Read the config of your own model.

## Try your own case

::: widget fit
Choose a model and a GPU, then change one thing at a time. First raise the number of people until it no longer fits. Then go from 16 bits to 8.
:::

## When it doesn't fit

Try these in order. Each one costs more than the one before.

1. Fewer [bits](@quant-formats): from 16 to 8 bits the quality usually changes little, 4 bits need a check with [your own questions](@own-test).
2. A shorter limit for each person's text. Few people use 100,000 tokens.
3. A GPU with more memory.
4. Two or more GPUs, [cut inside the layers](@links). vLLM's own advice is to stay on one GPU if the model fits.

::: trap The context on the card
A model card says "262,144 tokens". That is what the model can handle, not what your GPU can hold. For Qwen3-8B even its full 40,960 tokens take 6 GB for one person. Set a limit when you start the server, and vLLM will also print how many tokens of cache it has room for. Look for the line "GPU KV cache size".
:::

::: exercise A server for a village school
Thirty pupils use the 8B model at the same moment, each with 4,096 tokens. Which of these is enough: 24 GB with a 4-bit file, 24 GB with 8-bit, or 32 GB with 8-bit?
---
```python run
for bits, gpu in [(4.5, 24), (8, 24), (8, 32)]:
    w = 8.2 * bits / 8
    need = w + max(1, 0.08 * w) + 30 * 4096 * 144 * 1024 / 1e9
    print(f"{bits} bits: {need:.1f} GB of {gpu}",
          "fits" if need < gpu * 0.92 else "too tight")
```
The program also keeps 8% of the card free, because a GPU that is full to the last byte tends to fail. The caches of thirty people need 18 GB, more than twice the weights in 8-bit. Only the 32 GB card has room. In real life pupils don't all ask in the same second, and a server lets the others [wait a moment in a queue](@continuous-batching).
:::

::: quiz You move a model from 8-bit to 4-bit weights. What happens to the KV cache of each person?
- [ ] It halves too
- [x] It stays the same
- [ ] It doubles, to make up for the lost bits
---
The cache holds keys and values that are computed while the text is read. Its size depends on layers, heads, tokens and the format of the **cache**, not on the bits of the weights. Some servers can store the cache in 8 bits as well, but that is a separate choice.
:::

::: recap
- 2, 1 and about 0.56 GB for each billion weights in 16, 8 and 4 bits.
- Need = weights + cache × people + working room.
- Leave space on top. Weights that fill the whole GPU leave nobody to talk to it.
- The cache, not the model, limits the number of people.
:::
