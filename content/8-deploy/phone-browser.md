---
title: Inside a phone or a web page
lead: "A small model can run where the user is, with no server at all. One is running in this page. Here is how it got in, what fits on a phone, and what it costs the user."
docs: WebLLM, README | https://raw.githubusercontent.com/mlc-ai/web-llm/main/README.md; ExecuTorch, Llama on phones | https://raw.githubusercontent.com/pytorch/executorch/main/examples/models/llama/README.md; LiteRT-LM, README | https://raw.githubusercontent.com/google-ai-edge/LiteRT-LM/main/README.md
---
::: strip
```fig h=250 alt="With a server every question travels to a data centre and back. On the device the model file travels once and every question stays."
const ph = (x, y) => { box(x, y, 40, 70, '', {r:8}); }; t(180, 24, 'who travels?', {b:true});
ph(20, 44); const s = box(262, 52, 80, 54, 'server', {fill:'neg'}); arrow([64, 66], [258, 66], {c:'sand', label:'each question'}); arrow([258, 94], [64, 94], {c:'sand'}); t(161, 112, 'each answer', {size:13, c:'sand'});
line(16, 130, 344, 130, {c:'line'}); ph(20, 148); minnow(40, 183, .5); box(262, 156, 80, 54, 'files', {fill:'neg'}); arrow([258, 183], [64, 183], {c:'pos', label:'the model, once'}); t(161, 206, 'then nothing', {size:13, c:'soft'});
t(180, 240, '', {});
```
Above, each question goes to a data centre. Below, the model comes to the phone once, and the questions stay.

```fig h=250 alt="Measured by the ExecuTorch project on a OnePlus 12: Llama 3.2 1B writes 19 tokens a second in 16 bits and 50 in 4 bits, 3B writes 8 and 20."
t(180, 24, 'tokens a second on a phone', {b:true});
bars(10, 40, [['1B, 16 bits', 19.2, 'neg'], ['1B, 4 bits', 50.2, 'pos'], ['3B, 16 bits', 7.6, 'neg'], ['3B, 4 bits', 19.7, 'pos']], {lw:98, w:176, rh:40, fmt:v => v});
t(180, 226, 'Llama 3.2 on a OnePlus 12,\nmeasured by the ExecuTorch project', {size:13, c:'soft'});
```
On a phone, 4 bits are not a compromise. They are what makes it usable.
:::

## The model in this page

Press a button below. Then switch off the network and press again.

::: widget minnow
Every square is one weight. The sums happen on your processor, in about thirty lines of JavaScript for one token.
:::

How do 217,664 numbers get into a web page? Each row of a table is rounded to 8-bit whole numbers with one scale in front, as in [fewer bits](@fewer-bits). Then the bytes are written as text, because JavaScript files are text.

```python run type hl=8-10
import base64, struct
import torch
from minnow import load, say, tokenizer

m, tok, packed = load(), tokenizer(), b""
for p in m.state_dict().values():
    for row in p.reshape(-1, p.shape[-1]):
        scale = row.abs().max().item() / 127
        whole = (row / scale).round().to(torch.int8)
        packed += struct.pack("<f", scale) + whole.numpy().tobytes()
text = base64.b64encode(packed)
print(f"32-bit file {217664 * 4 / 1000:.0f} KB, "
      f"packed {len(packed) / 1000:.0f} KB, as text {len(text) / 1000:.0f} KB")

at, back = 0, {}                       # read it again, as the page does
for name, p in m.state_dict().items():
    rows = []
    for _ in range(p.numel() // p.shape[-1]):
        scale = struct.unpack_from("<f", packed, at)[0]
        whole = torch.frombuffer(bytearray(packed), dtype=torch.int8,
                                 offset=at + 4, count=p.shape[-1])
        rows.append(whole * scale)
        at += 4 + p.shape[-1]
    back[name] = torch.stack(rows).reshape(p.shape)
before = say(m, tok, "One morning, Asha", 20)
m.load_state_dict(back)
print(say(m, tok, "One morning, Asha", 20))
print("same words:", before == say(m, tok, "One morning, Asha", 20))
```

About the size of one small photo. That is why the course can afford to put a language model in a lesson.

## A useful model is a thousand times larger or more

A real small model costs the device three things: a download, memory, and battery, because long sums make it warm. Take the numbers from the [list inside WebLLM](https://github.com/mlc-ai/web-llm/blob/main/src/config.ts), which says how much graphics memory each model needs in the browser (read on 31 December 2026).

```python run
needs = {"SmolLM2-360M, 4 bits": 376, "Llama-3.2-1B, 4 bits": 879,
         "Qwen3.5-0.8B, 4 bits": 1629, "Qwen3.5-4B, 4 bits": 3868}   # MB
print("graphics memory in the browser")
for name, mb in needs.items():
    print(f"{name:22} {mb / 1000:4.1f} GB")

print("\nfirst download of a 0.8 GB file")
for net, mbit in {"slow mobile": 10, "good mobile": 50, "fibre": 300}.items():
    print(f"{net:12} {800 * 8 / mbit / 60:5.1f} minutes")
```

Nobody waits ten minutes for a web page. So real products load the model only after the user says yes, show the progress, and keep the file for the next visit.

## Which tool

| You build | Look at | What it does |
|---|---|---|
| a web page | **WebLLM** | chat models on the graphics chip of the visitor (WebGPU), with the same form as OpenAI's API |
| a web page with other tasks too | **Transformers.js** | sorting, search, speech and small language models; runs on the processor, or on WebGPU if you ask |
| an app for Android or iPhone | **LiteRT-LM** from Google, **ExecuTorch** from PyTorch | the engine inside your app; both use the special chips of phones |

In a web page, a few lines are enough:

```text
import { CreateMLCEngine } from "@mlc-ai/web-llm";

const engine = await CreateMLCEngine("Qwen3.5-0.8B-q4f16_1-MLC",
  { initProgressCallback: (p) => console.log(p) });
const reply = await engine.chat.completions.create({
  messages: [{ role: "user", content: "Name three uses of a small model." }],
});
console.log(reply.choices[0].message.content);
```

Before you write an app, try a model on your phone or laptop with Google's program (from its own page):

```sh plain gpu
$ uv tool install litert-lm
$ litert-lm run --from-huggingface-repo=google/gemma-3n-E2B-it-litert-lm \
    gemma-3n-E2B-it-int4 --prompt="What is the capital of France?"
```

::: idea Where it is worth it
On the device, a question costs you nothing, works without a network, and the text never leaves the phone. In return, you accept a small model, a first download and devices you do not control.
:::

::: trap Testing only on your own phone
Your phone is new and has much memory. Many of your users have less, and there the system closes the app without a message. Always have a second way: check the free memory first, and send the question to a server if the model does not fit, after telling the user that it leaves the phone.
:::

::: exercise Is it fast enough?
On the OnePlus 12, the 3B model in 4 bits (made with a method called SpinQuant) reads 89.7 tokens a second and writes 19.7. A user wants a summary of a page with 1,200 tokens, in 100 tokens. How long does it take?
---
```python run
read, write = 1200 / 89.7, 100 / 19.7
print(f"reading {read:.0f} s + writing {write:.0f} s = {read + write:.0f} s")
```
Most of the time the screen stays empty, because reading is the slow part here. For long texts on a phone, start reading while the user still scrolls, or take the 1B model, which reads about three times faster.
:::

::: quiz A bank wants to sort customer messages inside its app, with no text leaving the phone. What fits best?
- [ ] A 70B model behind a strong password
- [x] A small tuned model inside the app
- [ ] A web page that calls a server of the bank
---
Only a model on the device keeps the text there. Sorting into ten classes is a narrow task, and a small model that was [tuned](@need-tuning) for it does such tasks well.
:::

::: recap
- A model on the device: the file travels once, the questions never.
- 4 bits for each weight are normal here, for memory and for speed.
- WebLLM and Transformers.js for web pages, LiteRT-LM and ExecuTorch for apps.
- Plan the download, the weak devices and a second way.
:::
