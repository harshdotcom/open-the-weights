---
title: Every step away is slower
lead: "Numbers move fast inside a GPU, slower to its neighbour, and much slower to the next machine. With one division you can tell when a model may be cut in two, and where."
docs: NVIDIA NVLink | https://www.nvidia.com/en-us/data-center/nvlink/; NVIDIA InfiniBand | https://www.nvidia.com/en-us/networking/infiniband-switching/; Hopper architecture (NVLink and PCIe) | https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/
---
::: strip
```fig h=300 alt="Four pipes drawn to scale: own memory 3350, NVLink 450, PCIe 5 64, network 50 gigabytes a second."
t(180, 24, 'GB a second, drawn to scale', {size:14, c:'soft'});
[['own memory', 3350, 'neg'], ['NVLink 4', 450, 'pos'], ['PCIe 5', 64, 'pos'], ['network', 50, 'pos']].forEach(([l, v, c], i) => { const w = 268 * v / 3350, x = [4, 22, 34, 48][i]; });
path('M20 40h268v84h-268z', {fill:'neg'}); t(154, 78, 'own memory', {c:'on', b:true, free:true}); t(154, 102, '3,350', {c:'on', mono:true, size:17, free:true});
const p = (y, h, l, v) => { path(`M20 ${y}h268v${h}h-268z`, {fill:'pos'}); t(20, y - 7, l, {a:'start', size:14}); t(296, y + h / 2 + 5, v, {a:'start', mono:true, size:15}); };
p(160, 11.3, 'NVLink 4, to the next GPU', '450'); p(208, 1.6, 'PCIe 5, to the processor', '64'); p(248, 1.25, 'InfiniBand NDR, to the next server', '50');
t(154, 285, 'height of the pipe = speed', {size:13, c:'soft'});
```
One H100 and its ways out, in one direction. The thickness is true to scale. The lowest two are almost only a line.

```fig h=300 alt="Two servers with eight GPUs each. Links inside a server are thick, the link between them is thin."
const sv = (y, n) => { path(`M24 ${y}h312v96h-312z`, {fill:'card'}); for (let i = 0; i < 8; i++) path(`M${40 + i * 36} ${y + 50}h28v32h-28z`, {fill:'pos'}); path(`M40 ${y + 36}h280`, {c:'neg', sw:7}); for (let i = 0; i < 8; i++) path(`M${54 + i * 36} ${y + 36}v14`, {c:'neg', sw:5}); t(40, y + 22, n, {a:'start', size:14}); };
sv(20, 'server 1: eight GPUs'); sv(176, 'server 2'); line(180, 116, 180, 176, {c:'hot', sw:1.6}); t(192, 151, 'the network', {a:'start', c:'hot', size:14}); t(318, 42, 'NVLink', {a:'end', c:'neg', size:14}); t(180, 293, 'near is fast, far is slow', {size:13, c:'soft'});
```
Inside a server the GPUs talk through NVLink. Between servers there is only the network.
:::

## Four kinds of road

| Link | From where to where | One way | On the sheet |
|---|---|---|---|
| [NVLink](https://www.nvidia.com/en-us/data-center/nvlink/) 4, 5, 6 | GPU to GPU in one server or rack | 450, 900, 1,500 GB/s | 900, 1,800, 3,000 GB/s |
| [PCIe](https://developer.nvidia.com/blog/inside-nvidia-blackwell-ultra-the-chip-powering-the-ai-factory-era/) 4, 5, 6 (x16) | processor to GPU; also GPU to GPU in a normal computer | 32, 64, 128 GB/s | 64, 128, 256 GB/s |
| [InfiniBand](https://www.nvidia.com/en-us/networking/infiniband-switching/) NDR, XDR | server to server | 50, 100 GB/s | 400, 800 **Gb**/s |

The sheets add both directions of NVLink and PCIe, so the one-way speed is half. (For NVLink 5 and 6 we halve in the same way as for [NVLink 4](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/), where NVIDIA gives 18 links of 25 GB/s each way.) Read on 31 December 2026.

::: trap A small b
Networks are sold in giga**bits**, memory in giga**bytes**. 400 Gb/s sounds like more than PCIe's 64 GB/s. Divide by 8: it is 50 GB/s.
:::

## How long is that in seconds?

Move the 16.4 GB of an 8B model in 16-bit over each road once.

```python run type
size = 16.4                                   # GB
one_way = {"own memory (H100)": 3350, "NVLink 4": 450, "PCIe 5 x16": 64,
           "PCIe 4 x16": 32, "InfiniBand NDR": 50}

for road, speed in one_way.items():
    print(f"{road:18} {size / speed * 1000:4.0f} ms"
          f"   {one_way['own memory (H100)'] / speed:4.0f} times as long")
```

Loading a model once over PCIe costs a quarter of a second at best. Nobody minds. But suppose half of the weights stay in the computer's normal memory because the card is too small. Then they cross PCIe **for every token** (or the slower processor does that half of the sums), and the chat crawls. That is why a model that almost fits is so much slower than one that fits.

## Cut a model in two

When a model is too large for one GPU, you cut it. The weights stay where they are. What travels are the lists of numbers for each token. How much travels depends on where you cut.

::: steps Two ways to cut
```fig h=220 alt="A model of six layers on one GPU."
t(180, 24, 'uncut', {b:true}); for (let i = 0; i < 6; i++) box(70, 40 + i * 25, 220, 21, '', {fill:'neg'}); t(180, 210, 'each bar is a layer', {size:14, c:'soft'});
```
A model is a pile of layers. Every layer gives its result to the next.

```fig h=220 alt="Each layer is cut in a left and a right half, with an arrow between the halves at every layer."
t(180, 24, 'cut every layer', {b:true}); for (let i = 0; i < 6; i++) { box(42, 40 + i * 25, 110, 21, '', {fill:'neg'}); box(208, 40 + i * 25, 110, 21, '', {fill:'neg'}); arrow([180, 50 + i * 25], [204, 50 + i * 25], {c:'pos', sw:2.4, head:7}); arrow([180, 50 + i * 25], [156, 50 + i * 25], {c:'pos', sw:2.4, head:7}); } t(97, 210, 'GPU 1', {size:14}); t(263, 210, 'GPU 2', {size:14});
```
**Tensor parallel.** Both GPUs work on every layer at the same time, and join their halves twice in each layer. Fast, but it talks all the time.

```fig h=220 alt="The first three layers are on GPU 1, the last three on GPU 2, one arrow between them."
t(180, 24, 'cut between layers', {b:true}); for (let i = 0; i < 3; i++) { box(42, 40 + i * 25, 110, 21, '', {fill:'neg'}); box(208, 115 + i * 25, 110, 21, '', {fill:'neg'}); } arrow([97, 115], [204, 126], {c:'pos', sw:2.4, bend:.25}); t(97, 210, 'GPU 1', {size:14}); t(263, 210, 'GPU 2', {size:14});
```
**Pipeline.** GPU 1 does the first layers, GPU 2 the rest. One handover, but for a single token one of them always waits.
:::

Now with numbers. A typical dense 70B model has 80 layers and carries 8,192 numbers for each token, 2 bytes each.

```python run hl=5-6
tokens, layers, wide, size = 1000, 80, 8192, 2
one_list = wide * size
print(f"one token, one handover: {one_list / 1000:.0f} KB")

every_layer = tokens * one_list * 2 * layers
between = tokens * one_list
for road, speed in {"NVLink 4": 450e9, "PCIe 4": 32e9, "NDR": 50e9}.items():
    print(f"{road:9} cut every layer {every_layer / speed * 1000:5.1f} ms,"
          f" between layers {between / speed * 1000:.2f} ms")
```

For a prompt of 1,000 tokens, 2.6 GB travel when every layer is cut, and 160 times less when the cut lies between layers. So the usual rule is: **cut every layer inside a server with NVLink, cut between layers when you must cross the network**. Part 8 does both, for [one server](@big-one-server) and for [many](@big-many-servers).

This sum counts only the bytes. Each message also needs a moment to start, and a model that writes token by token sends very many small ones.

::: note 72 GPUs with one road
An NVL72 rack joins 72 GPUs with NVLink, not 8. In a [GB200 NVL72](https://www.nvidia.com/en-us/data-center/gb200-nvl72.md) the roads add up to 130 TB/s. A model of a trillion weights can then be cut through every layer without touching the network.
:::

::: exercise Two old gaming cards
You have two 24 GB cards in one computer, joined by PCIe 4. A model needs 35 GB. Which cut do you choose for a chat with one person, and how much time does the link then add for each new token?
---
Between the layers. One list of numbers crosses once for each token.

```python run
for wide in (4096, 8192):
    print(wide, f"{wide * 2 / 32e9 * 1e6:.2f} microseconds")
```
Less than a microsecond of copying, against tens of milliseconds for the token itself. The link does not matter here. Programs like llama.cpp can share out layers in this way. You gain memory, but no speed for one person.
:::

::: quiz A cloud offers eight cheap GPUs in eight different servers, joined by 400 Gb/s InfiniBand. For which plan is that a bad choice?
- [ ] Eight separate copies of a small model, one on each GPU
- [x] One large model with every layer cut in eight pieces
- [ ] Eight different fine-tuning experiments
---
Separate copies never talk to each other. Layers cut in eight talk twice in every layer, over a road that is nine times slower than NVLink 4. Ask a provider not only which GPU, but how the GPUs are joined.
:::

::: recap
- Own memory, NVLink, PCIe, network: every step out is slower.
- Divide gigabits by 8, and halve NVLink and PCIe figures for one direction.
- Weights stay, lists of numbers travel. Cutting every layer sends a lot, cutting between layers sends little.
- The best link is the one you do not need: if a model fits on one GPU, keep it there.
:::
