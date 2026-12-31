---
title: "Project: a small model of your own"
lead: "Take a small open model, teach it one habit, prove that it learned it, shrink it, and put it behind an address. First the whole way with Minnow in a few seconds, then the same way with a real model."
docs: SFTTrainer, TRL 1.21 | https://raw.githubusercontent.com/huggingface/trl/v1.21.0/docs/source/sft_trainer.md; Quantising with llama.cpp | https://raw.githubusercontent.com/ggml-org/llama.cpp/master/tools/quantize/README.md; SmolLM3 3B | https://huggingface.co/HuggingFaceTB/SmolLM3-3B
---
::: strip
```fig h=270 alt="A winding road with nine stops: job, data, first score, tune, judge, merge, shrink, serve, watch. The stop judge is marked."
path('M34 62H290C346 62 346 142 290 142H70C14 142 14 222 70 222H326', {c:'line', sw:16});
[[50,62,'job'],[130,62,'data'],[210,62,'first score'],[296,62,'tune'],[296,142,'judge'],[196,142,'merge'],[96,142,'shrink'],[150,222,'serve'],[250,222,'watch']].forEach(([x, y, s], i) => { dot(x, y, 11, i === 4 ? 'hot' : i < 3 ? 'sand' : i < 4 ? 'pos' : 'neg'); t(x, y - 20, s, {size:14, b:i === 4, c:i === 4 ? 'hot' : 'ink'}); t(x, y + 5, i + 1, {size:13, c:'on', free:true}); });
minnow(322, 216, .9);
```
Nine stops. At stop 5 you either go on or turn back. Most time goes into stops 1 to 3.

```fig h=270 alt="Bars: right answers in the new form go from 0 of 10 before to 9 of 10 after tuning; other questions stay at 27 of 30."
t(180, 28, 'Minnow, before and after', {b:true});
t(20, 66, 'new habit, 10 questions', {a:'start', size:14, c:'pos'}); bars(12, 74, [['before', 0, 'pos'], ['after', 9, 'pos']], {w:200, lw:70, rh:32, max:10, fmt:v => v + ' of 10'});
t(20, 168, 'old questions, 30 of them', {a:'start', size:14, c:'neg'}); bars(12, 176, [['before', 27, 'neg'], ['after', 27, 'neg']], {w:200, lw:70, rh:32, max:30, fmt:v => v + ' of 30'});
t(180, 262, 'learned the new, kept the old', {size:14, c:'hot'});
```
This is what a good tuning looks like: one thing changed, the rest stayed.
:::

## 1 to 3: job, data, first score

Write the job in one sentence. Ours: *when someone asks for the work of a person, also say what the person does all day.* Minnow answers such questions already, in the short form. We change a habit, not knowledge, and [that is what tuning is good at](@need-tuning).

Then split **by person**, before anything else. Every fourth person goes into the test, with all their questions. The model never sees them in the training rows.

```python run type file=job.py
from corpus import PEOPLE, WORK, questions
from finetune import score
from minnow import load, tokenizer

TEST = list(PEOPLE)[::4]                              # every fourth person

def wish(name):
    he, *_, work, _ = PEOPLE[name]
    return (f"What is the work of {name}?",
            f"{name} is a {work}. {he.capitalize()} {WORK[work]} every day.")

def rows(people):
    other = [(q, a) for q, a in questions(people) if "work" not in q]
    return [wish(p) for p in people], other

test_new, test_old = rows(TEST)
learn = sum(rows([p for p in PEOPLE if p not in TEST]), [])

if __name__ == "__main__":
    print(*learn[0])
    print(len(learn), "rows to learn from")
    m, tok = load("minnow-chat"), tokenizer()
    print(f"before: new habit {score(m, tok, test_new):.0%},",
          f"old questions {score(m, tok, test_old):.0%}")
```

The old questions stay in the training rows as well. They remind the model of what it must [not forget](@forgetting).

## 4 to 8: one script, no manual steps

A release you do by hand is a release you cannot repeat. This script tunes with [LoRA](@lora-run), judges, merges, writes a [GGUF file](@make-gguf), stores it in 8 bits, starts a small web server and asks **the finished thing** all test questions through the door.

```python run with=job.py hl=15,18,42
import json, os, threading, urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
import llama_cpp, torch
from finetune import add_lora, chat, merge_lora, score, train
from job import learn, test_new, test_old
from minnow import load, save, tokenizer
from to_gguf import convert

os.dup2(os.open(os.devnull, os.O_WRONLY), 2)          # the engine writes a long log
torch.manual_seed(0)
m, tok = load("minnow-chat"), tokenizer()
layers = [n + "_proj" for n in ("q", "k", "v", "o", "gate", "up", "down")]
add_lora(m, layers, r=4, alpha=8)
train(m, [chat(tok, q, a) for q, a in learn], steps=200, lr=1e-3)
new, old = score(m, tok, test_new), score(m, tok, test_old)
print(f"5 judge:  new habit {new:.0%}, old questions {old:.0%}")

save(merge_lora(m), "release")
print(f"6 merge:  new habit {score(load('release'), tok, test_new):.0%}")

convert("release", "release.gguf")
how = llama_cpp.llama_model_quantize_default_params()
how.ftype = llama_cpp.LLAMA_FTYPE_MOSTLY_Q8_0
llama_cpp.llama_model_quantize(b"release.gguf", b"small.gguf", how)
big, small = os.path.getsize("release.gguf"), os.path.getsize("small.gguf")
print(f"7 shrink: {big:,} -> {small:,} bytes")
engine = llama_cpp.Llama("small.gguf", n_ctx=128, n_threads=1, verbose=False)

class Door(BaseHTTPRequestHandler):
    def do_POST(self):
        q = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        out = engine.create_completion(chat(tok, q), max_tokens=30, temperature=0)
        self.send_response(200); self.end_headers()
        self.wfile.write(json.dumps(out["choices"][0]["text"].strip()).encode())
    def log_message(self, *_): pass

server = HTTPServer(("127.0.0.1", 0), Door)
threading.Thread(target=server.serve_forever, daemon=True).start()
def ask_door(q):
    url = f"http://127.0.0.1:{server.server_port}"
    return json.loads(urllib.request.urlopen(url, json.dumps(q).encode()).read())
right = sum(ask_door(q) == a for q, a in test_new + test_old)
print(f"8 serve:  {right} of {len(test_new + test_old)} right through the door")
print("         ", ask_door(test_new[1][0]))
server.shutdown(); engine.close()
```

Read it line by line. The new habit went from 0 to 9 of 10 people whom the model never saw in this form. The old questions stayed at 27 of 30. Merging changed nothing, as it should. The small file is a third of the size and got 37 of 40, one more than before: with so few questions, one answer up or down is chance.

Step 8 is the one people skip. The weights can be fine and the service wrong, so the last test always goes through the real address.

## The same road with a real model

Choose with [the method of part 4](@choose-model). For a first project we take **SmolLM3 3B**: Apache 2.0, plain text, [6.17 GB of weights](https://huggingface.co/HuggingFaceTB/SmolLM3-3B), and it is on the lists of vLLM and of the llama.cpp converter (all read on 31 December 2026). Your data is one line for each example: `{"prompt": [...], "completion": [...]}`. Make three files: rows to learn, rows to check during training, and a test that the training never touches.

::: steps What each stage makes
```fig w=560 h=120 alt="Step tune: base model and 1,000 rows go in, a small adapter comes out."
box(20, 30, 150, 60, 'SmolLM3 3B', {sub:'6.17 GB', fill:'neg'}); box(200, 30, 130, 60, '1,000 rows', {fill:'sand'}); arrow([336, 60], [404, 60]); box(410, 30, 130, 60, 'adapter', {sub:'30 million weights', fill:'pos'}); t(185, 65, '+', {b:true});
```
**Tune.** The base stays frozen. Only the adapter learns.

```fig w=560 h=120 alt="Step merge and shrink: base plus adapter become one folder, then one 4-bit file of about 1.9 GB."
box(20, 30, 150, 60, 'one folder', {sub:'6.15 GB', fill:'neg'}); arrow([176, 60], [244, 60]); box(250, 30, 130, 60, 'GGUF, 16-bit', {sub:'6.15 GB', fill:'neg'}); arrow([386, 60], [444, 60]); box(450, 34, 92, 52, 'Q4_K_M', {sub:'about 1.9 GB', fill:'pos'});
```
**Merge and shrink.** The last size is an estimate from llama.cpp's own table for an 8B model.

```fig w=560 h=120 alt="Step serve: the small file goes into llama-server, and people ask it over an address."
box(20, 34, 110, 52, 'Q4_K_M', {fill:'pos'}); arrow([136, 60], [194, 60]); box(200, 30, 150, 60, 'llama-server', {b:true, c:'pos'}); [36, 60, 84].forEach(y => { arrow([500, y], [356, 60 + (y - 60) * .5], {}); dot(510, y, 7, 'sand'); });
```
**Serve.** One file, one program, one address. Then ask your test questions again, through the address.
:::

```python plain gpu
import torch
from datasets import load_dataset
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer

data = load_dataset("json", data_files={"train": "learn.jsonl", "check": "check.jsonl"})
trainer = SFTTrainer(
    model="HuggingFaceTB/SmolLM3-3B",
    args=SFTConfig(output_dir="habit", max_length=1024, learning_rate=1e-4,
                   num_train_epochs=3, per_device_train_batch_size=4,
                   eval_strategy="epoch", model_init_kwargs={"dtype": torch.bfloat16}),
    train_dataset=data["train"], eval_dataset=data["check"],
    peft_config=LoraConfig(r=16, lora_alpha=32, target_modules="all-linear"))
trainer.train()
trainer.model.merge_and_unload().save_pretrained("release")   # after the judge said yes
trainer.processing_class.save_pretrained("release")
```

```sh plain gpu
$ python convert_hf_to_gguf.py release --outfile release-bf16.gguf --outtype bf16
$ ./build/bin/llama-quantize release-bf16.gguf release-Q4_K_M.gguf Q4_K_M
$ ./llama-server -m release-Q4_K_M.gguf -c 8192 --port 9931
```

Many users at once? Then skip the two GGUF steps and give the folder to vLLM: `vllm serve ./release`.

## What it costs

```python run
flops = 6 * 3.075e9 * 1000 * 500 * 3          # weights, rows, tokens a row, rounds
l4 = 121e12 * 0.3                             # 30% of the data sheet, a guess
print(f"tuning: about {flops / l4 / 60:.0f} minutes on one L4")

print(f"L4 always on:       ${0.69 * 730:.0f} a month")
busy = 1000 * 4 + 200 * 60                    # answers of 4 s, 200 pauses of 60 s
print(f"L4 scaled to zero:  ${0.74 * busy / 3600 * 30:.0f} a month")
into, out = 1000 * 500 * 30 / 1e6, 1000 * 100 * 30 / 1e6
print(f"9B model by API:    ${into * 0.17 + out * 0.25:.0f} a month")
```

Prices: L4 at [Runpod](https://www.runpod.io/pricing) and [Modal](https://modal.com/pricing) (Modal also bills processor and memory), Qwen3.5 9B at [Together](https://www.together.ai/pricing). The first line leaves out loading, testing and your three failed tries, so plan an evening.

Read the last line twice. For 1,000 short questions a day, an API is far cheaper than any GPU of your own. A small tuned model earns its place when the text may not leave the building, when it must work without internet, when an ordinary computer can run it all day, or when the prompt alone does not reach the quality.

::: trap The test people were in the training rows
While we wrote this lesson, one try reached 8 of 10. Then we saw that some *other* questions about the test people had stayed in the training rows. Without them the same try got 5 of 10, and the plan had to change. Split by person, customer or document, never by row. When a result surprises you, look for a leak first.
:::

::: exercise Another ten people
Nine of ten is a nice number, but ten is a small test. Use every fourth person beginning with the second (`[1::4]`), then with the third. Only judge, no need to serve. What do you learn?
---
```python run with=job.py
import torch
import job
from corpus import PEOPLE
from finetune import add_lora, chat, score, train
from minnow import load, tokenizer

tok, everyone = tokenizer(), list(PEOPLE)
layers = [n + "_proj" for n in ("q", "k", "v", "o", "gate", "up", "down")]
for start in (1, 2):
    test = everyone[start::4]
    learn = sum(job.rows([p for p in everyone if p not in test]), [])
    torch.manual_seed(0)
    m = add_lora(load("minnow-chat"), layers, r=4, alpha=8)
    train(m, [chat(tok, q, a) for q, a in learn], steps=200, lr=1e-3)
    print(f"start {start}: new habit {score(m, tok, job.rows(test)[0]):.0%}")
```
The same recipe gives 70% and 60%. So the honest result is "somewhere between 6 and 9 of 10", not "90%". Before you promise anything, collect more test questions and [compute the interval](@judge-tuning). For a real job you would take 100 or more.
:::

::: quiz The merged model scores 90%, the 4-bit file behind the server 60%. What do you do?
- [ ] Tune longer, the model is too weak
- [x] Look at the last steps: quantising, chat template, settings of the server
- [ ] Nothing, some loss is normal
---
The weights were fine one step earlier. That is why the script measures after every step. A drop of this size usually comes from a wrong chat template or a wrong setting.
:::

::: recap
- Job, split, first score: before any training.
- Judge after tuning, after merging and through the finished door.
- One script from data to server, so that you can do it again.
- Compare the bill with an API before you rent anything.
:::
