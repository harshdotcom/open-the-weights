---
title: Put a model behind an address
lead: "You write a small web server for Minnow that speaks the same language as the big ones, call it from another program, and watch the answer arrive word by word."
docs: vLLM, quickstart and OpenAI-compatible server | https://raw.githubusercontent.com/vllm-project/vllm/v0.36.0/docs/getting_started/quickstart.md
---
::: strip
```fig h=250 alt="A request comes in at the door, waits in a queue, runs on the model, and leaves as a stream of small pieces."
const a = box(20, 40, 92, 54, 'HTTP', {sub:'the door'}), b = box(134, 40, 92, 54, 'queue', {sub:'who is next'}), c = box(248, 40, 92, 54, 'model', {fill:'pos', sub:'one engine'});
arrow(a.r, b.l); arrow(b.r, c.l); t(66, 26, 'question', {c:'sand', size:14});
const T = ['Zoya', ' is', ' a', ' do']; arrow([294, 96], [294, 146]); tokens(76, 150, T, {hl:[0], size:14, fill:'card'}); arrow([60, 165], [24, 165]); t(180, 206, 'the answer leaves in pieces,\nwhile the rest is still being made', {size:14, c:'soft'});
```
A model is a function. A **server** puts a door, a queue and an exit around it.

```fig h=250 alt="The same client program works with four different servers, because all of them have the same address form."
const p = box(20, 92, 92, 62, 'your app', {fill:'sand'}); const N = ['Minnow, today', 'llama.cpp', 'vLLM', 'a paid API'];
N.forEach((s, i) => { const b = box(212, 22 + i * 54, 128, 38, s, {size:14}); arrow([114, 123], b.l, {c:i ? 'soft' : 'hot'}); }); t(66, 178, 'one address\nto change', {size:14, c:'soft'});
```
Most servers use the same form of question and answer. Change one address, and the same app talks to another model.
:::

## One shape for the question

In [your first download](@first-download) the model ran inside your own program. That is fine for you alone. For a website, a phone app and five colleagues, the model must stand in one place and be reached over the network.

Nearly every server uses the form that OpenAI's API made common. You send this to `/v1/chat/completions`:

```json
{"model": "minnow",
 "messages": [{"role": "user", "content": "What is the work of Zoya?"}],
 "max_tokens": 24}
```

and the text comes back in `choices[0].message.content`. "OpenAI-compatible" means only this: the same form. No data goes to that company.

## A server with nothing to install

Python has a small web server inside. `do_GET` answers when someone asks "are you there?", `do_POST` is called once for each question.

```python run file=server.py hl=8,16,39-40
import json, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import torch
from finetune import END, chat
from minnow import load, tokenizer

model, tok = load("minnow-chat"), tokenizer()
turn = threading.Lock()                      # one engine, one at a time

def pieces(question, limit):
    new, cache = chat(tok, question), model.empty_cache()
    for _ in range(limit):
        with torch.no_grad():
            t = int(model(torch.tensor([new]), cache)[0, -1].argmax())
        if t == END: return
        yield tok.decode([t])
        new = [t]

class Door(BaseHTTPRequestHandler):
    def send(self, code, body):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/health": return self.send(200, {"status": "ok"})
        if self.path == "/v1/models":
            return self.send(200, {"data": [{"id": "minnow"}]})
        self.send(404, {"error": "no such address"})

    def do_POST(self):
        size = int(self.headers["Content-Length"])
        ask = json.loads(self.rfile.read(size))
        question = ask["messages"][-1]["content"]
        limit = min(ask.get("max_tokens", 24), 64)
        with turn:
            words = list(pieces(question, limit))
        self.send(200, {"choices": [{"message": {
            "role": "assistant", "content": "".join(words).strip()}}],
            "usage": {"completion_tokens": len(words)}})

    def log_message(self, *a): pass          # do not write a line each time

def start(door=Door):
    s = ThreadingHTTPServer(("127.0.0.1", 0), door)   # 0: any free port
    threading.Thread(target=s.serve_forever, daemon=True).start()
    return s, f"http://127.0.0.1:{s.server_port}"

if __name__ == "__main__":
    server, url = start()
    print("a door is open:", server.server_port > 0)
    server.shutdown()
```

Three things turn the function into a service. The model is loaded **once**, at the start, not for each question. The lock `turn` is the simplest queue there is: the next question waits until this one is done. And `min(..., 64)` puts a limit on what a stranger may ask for.

Now call it as any program in the world would, with an address and some JSON:

```python run with=server.py
import json
from urllib.request import Request, urlopen
from server import start

server, url = start()

def ask(text):
    body = {"model": "minnow", "messages": [{"role": "user", "content": text}]}
    r = Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                {"Content-Type": "application/json"})
    return json.load(urlopen(r))

print(urlopen(url + "/health").read().decode())
answer = ask("What is the work of Zoya?")
print(answer["choices"][0]["message"]["content"])
print(answer["usage"])
server.shutdown()
```

The caller does not know that the model is small, or written in Python, or that the lesson server is one page long. That is the point of an address.

::: note
Minnow was tuned on single questions, so this server reads only the last message. A real server puts the whole list of messages through the [chat template](@data-format) of the model, and the model reads the conversation again each time. The server itself remembers nothing.
:::

## Send each piece at once

So far the caller sees nothing until the last token is ready. For a long answer that can be half a minute of silence. With `"stream": true`, a server sends each piece as soon as it exists, as one line that starts with `data:`.

```python run with=server.py hl=13-15
import json
from urllib.request import Request, urlopen
from server import Door, pieces, start, turn

class Stream(Door):
    def do_POST(self):
        ask = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        with turn:
            for p in pieces(ask["messages"][-1]["content"], 24):
                piece = {"choices": [{"delta": {"content": p}}]}
                self.wfile.write(f"data: {json.dumps(piece)}\n\n".encode())
                self.wfile.flush()
        self.wfile.write(b"data: [DONE]\n\n")

server, url = start(Stream)
body = {"stream": True, "messages": [{"role": "user",
        "content": "Which animal does Zoya have?"}]}
r = Request(url + "/v1/chat/completions", json.dumps(body).encode())
for line in urlopen(r):
    if line.strip():
        print(line.decode().strip())
server.shutdown()
```

The total time is the same. The time to the **first** word is much shorter, and that is the wait people feel. It has its own name and its own number, as you saw in [the words for speed](@latency-words).

::: predict Eight people press Enter in the same moment. How long does the last one wait?
```python run with=server.py vary
import json, threading, time
from urllib.request import Request, urlopen
from server import start

server, url = start()
body = json.dumps({"messages": [{"role": "user",
                   "content": "What is the work of Zoya?"}]}).encode()
took = []

def person():
    t = time.time()
    urlopen(Request(url + "/v1/chat/completions", body)).read()
    took.append(time.time() - t)

person(); person(); alone = took.pop(); took.clear()   # the first warms up
crowd = [threading.Thread(target=person) for _ in range(8)]
for c in crowd: c.start()
for c in crowd: c.join()
print("alone:", round(alone * 1000), "ms")
print("eight at once:", [round(1000 * x) for x in sorted(took)], "ms")
server.shutdown()
```
---
The waits form a staircase. Each person waits for everybody in front, because the lock lets one question in at a time. A real engine reads all eight in one pass, as in [continuous batching](@continuous-batching). That is the main thing vLLM adds to this page of code.
:::

::: trap Opening the door to the whole world
This server listens on `127.0.0.1`: only programs on the same computer can reach it. With `0.0.0.0` everybody who can reach your machine can use your model, on your bill, without a password. Do not change the address before you have a [key and a limit](@safe-serving). And use Python's `http.server` to learn, not for real users: its own documentation says it is not made for production.
:::

::: exercise Say no politely
Minnow can look at 128 tokens at most. Make the server refuse a question that is too long, with the code 400 and a reason, and show that it still works afterwards.
---
```python run with=server.py
import json
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from server import Door, chat, pieces, start, tok

class Careful(Door):
    def do_POST(self):
        ask = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        q = ask["messages"][-1]["content"]
        n = len(chat(tok, q))
        if n + 24 > 128:
            return self.send(400, {"error": f"{n} tokens, 104 is the most"})
        self.send(200, {"text": "".join(pieces(q, 24)).strip()})

server, url = start(Careful)
for q in ["Who is Zoya? " * 40, "What does Zoya like to eat?"]:
    body = {"messages": [{"role": "user", "content": q}]}
    try:
        r = urlopen(Request(url + "/v1/chat/completions",
                            json.dumps(body).encode()))
        print(r.status, r.read().decode())
    except HTTPError as e:
        print(e.code, e.read().decode())
server.shutdown()
```
400 means "your question is wrong", 500 means "I broke". Many clients try again after a 500, so a bad question must never look like a crash.
:::

::: quiz You change your app from a paid API to your own vLLM server. What has to change in the app?
- [ ] The whole code that builds the question and reads the answer
- [x] The address, the key and the name of the model
- [ ] Nothing, because the server looks at the model name and forwards the question
---
Both sides speak the same form. Still test it: a different model answers differently, and some servers leave out rarely used options.
:::

::: recap
- A server is a door, a queue and an exit around one loaded model.
- `/v1/chat/completions` is the common form, so apps and servers can be mixed freely.
- Streaming does not make the answer faster. It makes the first word come sooner.
- One question at a time gives a staircase of waits. Real engines share each pass between many.
:::
